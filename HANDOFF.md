# GFramekeep handoff

Updated 29 December 2026. Google Antigravity and OpenAI Codex share this workspace. See [AGENTS.md](AGENTS.md) for handoff rules.

## Start here

### Face Scan and Auto Grouping audit fixes

**Completed** — Fixed the Face Scan and Auto Grouping accuracy, queue, adapter, calibration, and index bugs found in the schema-16 audit. Version pins stay 1.0.8 / companion build 1008. Schema is 17. No installer, patch, or Xcode package was built.

PRs #8 and #11 left several unsafe or unfinished paths. Incremental Auto-group defaulted ON and Face Scan used it, with a 0.56 SFace floor and prototype-max matching, so lookalikes could merge. Global graph used 0.42/0.52 floors and skipped Vision veto, 512-D contradiction, and full cannot-link repair. The Face Scan queue and GPU batching toggles did not drive scanning or recognizer batches. Extra Face Scan samplers dropped detectable faces with the blur gate. Adapter training crashed on mixed 128/512-D labels. Calibration opened Super User copies unencrypted and reused the same labels as must-links. The incremental index went stale after merge/split and mixed embedding dimensions could hide matches.

What changed:

- Face Scan always finishes with full `auto_group_saved_faces`. Incremental stays available, defaults OFF, and now uses the same named-actress, cannot-link, 512-D contradiction, consensus-prototype, and stricter SFace/512-D floors. Config schema 4 turns incremental off once on existing installs.
- Blur gate is consistent across coarse, scene, co-star, and face-first samples, with the Laplacian floor recalibrated from 12 to 6 so short off-grid faces are kept.
- Index rebuilds after merge, split, separate, move, adapter retrain/reset, and full grouping. Search is per embedding dimension. Incremental candidate SQL no longer uses a correlated `COUNT(*)`.
- Scan-new and scan-folder enqueue through the Face Scan queue. Pause waits between videos, resume drains the queue, and cancel stops the running scan.
- GPU batching now batches W600K/AdaFace crops when enabled, with per-crop fallback. Hardware decode probes are cached.
- Adapter trains per dimension, holds calibration labels out of training, and applies the matching weights in legacy, graph, incremental, and the index.
- Calibration copies open with the profile encryption key, scores a held-out label split, and runs the mode the user actually uses. Applied thresholds include graph and incremental floors.
- Global graph uses blocked GEMM, safer floors (SFace 0.62 / 512-D 0.50), full cannot-link repair, named-actress repair, Vision veto, 512-D contradiction, and anti-chaining.
- Prototype consensus can no longer merge on one lucky prototype. `enable_multi_prototypes` now controls whether prototypes are kept and used.
- Sheet rescan reads `appearance_blob`. Exemplar sharpness/quality floors were relaxed for real video crops. Calibration actress ids remap after merges.
- Added `backend/tests/test_v113_grouping_golden_audit.py`, which fails on any false merge across legacy/graph/incremental, SFace-only and 512-D, adapter on/off, and sheet-only cases.

Touched: `backend/framekeep/__init__.py`, `api.py`, `config.py`, `db.py`, `face_quality.py`, `face_scan_queue.py`, `graph_cluster.py`, `grouping.py`, `grouping_adapter.py`, `grouping_calibration.py`, `hwaccel.py`, `incremental_grouping.py`, `prototypes.py`, `thumbnails.py`, `vector_index.py`, grouping tests, `scripts/bench_incremental_grouping.py`, `frontend/src/components/AISettingsView.tsx`, `HANDOFF.md`.

**Current state** — New golden tests passed. Frontend Vitest passed 40 tests. `tsc && vite build` passed. Full backend pytest on this Linux VM: 268 passed before the last speed-only index/graph edits; grouping suites were re-run after those edits. Remaining failures are the existing VM limits: `h264_nvenc` without CUDA, plus two checks that also fail on unmodified `main` once the ONNX packs are present (`test_029_version_bundled_packs_and_real_onnx_inference` tracklet fixture, `test_metadata_tags_ignore_source_root_and_keep_relative_folders`). Live preview confirmed Incremental Auto-group off, Legacy pairwise selected, and queue pause/resume notices. After-fix Olivetti 512-D: legacy/incremental precision 1.00 recall 0.987, graph precision 1.00 recall 0.992, zero false merges. SFace-only incremental false merges went from 36 to 0. 5k bench: full 1.17s, incremental 11.8s, graph 0.85s.

**Next step** — On Windows: update, leave Incremental Auto-group off, download AdaFace IR-101 if wanted, run Face Scan, then Auto-group saved faces. Turn Folder-assisted grouping off for studio/series folders. Use Job Status to pause or resume the Face Scan queue. Package only if the user asks.

**Watchouts** — Existing schema-16 databases migrate to 17 on open and gain `grouping_adapter.dim`. Config schema 4 turns incremental off once; a later explicit ON is kept. Face Scan revision is unchanged. Do not add a `.swift` file. Always use GFramekeep in UI copy. No version bump and no packaging scripts were run.

### Body cues, adapter, prototypes, incremental grouping, and Face Scan queue

**Completed** — Added within-scene body cues, an on-device grouping adapter, multi-prototype actress profiles, incremental Auto-group with a persisted vector index, and GPU/hwaccel/queue Face Scan plumbing. Version pins stay 1.0.8 / companion build 1008. Schema is 16. No installer, patch, or Xcode package was built. Sheet-serving and playback code were left alone.

- Body/outfit/hair cues use a documented HSV + gradient descriptor of the hair and torso bands. They link weak faces only inside one video/scene and never merge across videos. Setting: **Body, outfit and hair cues**.
- Same / Different / Split / Not this person / `vision_veto` / pinned anchors / calibration labels train a diagonal Mahalanobis adapter. It needs 6 Same and 6 Different labels, stays off if held-out false merges rise, and has Retrain / Reset in AI Settings.
- Actresses keep up to 5 prototypes. A strong match to any prototype counts, with consensus so one prototype cannot bridge two people. Actress detail shows Face profiles when crops exist.
- Incremental Auto-group matches new singleton videos against the persisted index (FAISS/hnswlib if present, numpy otherwise). Face Scan uses incremental grouping when the setting is on; a cancelled scan still finishes with a full regroup. Full Auto-group remains available.
- Face Scan frame extraction can try CUDA / D3D11VA / DXVA2 and falls back to software. Recognizer batching stays behind **GPU batching**. A persistent Face Scan queue supports pause / resume / cancel and survives worker restarts.

Touched: `backend/framekeep/appearance.py`, `backend/framekeep/grouping_adapter.py`, `backend/framekeep/prototypes.py`, `backend/framekeep/vector_index.py`, `backend/framekeep/incremental_grouping.py`, `backend/framekeep/hwaccel.py`, `backend/framekeep/face_scan_queue.py`, `backend/framekeep/grouping.py`, `backend/framekeep/graph_cluster.py`, `backend/framekeep/actress_cleanup.py`, `backend/framekeep/db.py`, `backend/framekeep/config.py`, `backend/framekeep/api.py`, `backend/framekeep/__init__.py`, `backend/tests/test_v112_body_adapter_index_queue.py`, schema assertions, `scripts/bench_incremental_grouping.py`, `frontend/src/components/AISettingsView.tsx`, `frontend/src/components/ActressesView.tsx`, `frontend/src/components/JobStatusView.tsx`, `frontend/src/test/adapter-queue.test.tsx`, `HANDOFF.md`.

**Current state** — Merged latest `main`, including the iOS HLS playlist fix. The only conflict was `HANDOFF.md`, resolved by keeping both new sections. New backend tests in `test_v112_body_adapter_index_queue.py` passed (8). Frontend Vitest passed 40 tests after merging `main`. `tsc && vite build` passed. Full backend pytest on this Linux VM before the merge: 223 passed, 18 failed, 1 skipped. The failures are the existing VM limits: missing gitignored ONNX/CLIP weights, `h264_nvenc` without CUDA, and a few model-dependent tagging checks. Synthetic 5k benchmark: incremental 0.79s, full 1.12s, batched 512-D scoring 0.0011s vs unbatched 0.085s, numpy index. Live preview confirmed the new Face & Grouping toggles, adapter Retrain/Reset, and queue pause/resume notices.

**Next step** — On Windows: leave the new defaults on, label at least 6 Same and 6 Different pairs then Retrain, run Face Scan so incremental grouping and 512-D backfill run, and use Job Status to pause/resume the queue. Switch to full Auto-group when you want a catalogue-wide regroup. Package only if the user asks.

**Watchouts** — Existing schema-15 databases migrate to 16 on open. Face Scan revision is now `det1103`. Adapter stays inactive until the label minimum and held-out guard pass. Body cues never cross videos. Do not add a `.swift` file. Always use GFramekeep in UI copy. No version bump and no packaging scripts were run.

### iOS in-app player stream error

**Completed** — Fixed companion in-app playback failing as soon as the user opened a video. Version pins stay 1.0.8 / companion build 1008. Schema stays 15. No installer, patch, or Xcode package was built.

Root cause, reproduced on this Linux worker with the same `POST /api/videos/{id}/stream-url` payload the iOS client sends (`quality=auto`, `container=fmp4`, `supported_codecs`, `force_hls` omitted):

- Catalogue videos are at least 120 seconds, so every HLS variant playlist is larger than 1 KiB. `GZipMiddleware` compressed `application/vnd.apple.mpegurl` when the client sent `Accept-Encoding: gzip`. A live 180s playlist was 4410 bytes identity and 353 bytes gzip.
- Default iOS quality is Auto, and Auto previously skipped Direct Play, so even H.264/HEVC MP4 files went through HLS.
- HTTPS playback is fetched by `LocalPinnedHLSProxy`. `URLSession` auto-decompresses gzip and can keep `Content-Encoding: gzip` plus the compressed `Content-Length`. The proxy forwarded those headers with the inflated body, so AVPlayer truncated the playlist and failed to open the stream. httpx reproduced the same mismatch: `Content-Length: 353` with a 4410-byte decompressed body.
- CPU `libx264 -preset ultrafast` also ignored `-profile:v high` and emitted Constrained Baseline while the master playlist advertised `avc1.640029`.

Fix:

- HLS playlists are excluded from gzip. Variant playlists now return identity bytes whose `Content-Length` matches the body.
- Auto and Native Direct Play compatible MP4/M4V/MOV (H.264/HEVC/AV1 + AAC). 720p/1080p and explicit codec choices still use HLS. Direct Play failure still falls back to HLS with `force_hls`.
- The pinned proxy requests `Accept-Encoding: identity` and drops mismatched gzip length headers if a compressed response still arrives.
- libx264 HLS now uses `veryfast` so High profile matches the advertised CODECS string.
- The player error screen names Direct Play vs HLS and offers Retry, Open in VLC, and Open in Infuse.

Touched: `backend/framekeep/api.py`, `backend/framekeep/streaming.py`, `backend/tests/test_v112_ios_playback_contract.py`, `companion/GFramekeep/GFramekeep/Playback/VideoPlayerView.swift`, `companion/GFramekeep/GFramekeep/Playback/PinnedHLSResourceLoader.swift`, `HANDOFF.md`.

**Current state** — New backend tests in `test_v112_ios_playback_contract.py` passed (3). Frontend Vitest passed 39 tests. `tsc && vite build` passed. Full backend pytest on this Linux VM after rebasing onto the Screenshot Sheet change: 219 passed, 18 failed, 1 skipped. The failures are the existing VM limits: missing gitignored ONNX/CLIP weights, `h264_nvenc` without CUDA, and a few model-dependent tagging checks. iOS was not compiled; the Swift edits still need a Mac/Xcode build.

**Next step** — On a Mac, compile the companion, pair with the updated PC worker, and play an H.264 MP4, an HEVC MP4, and an MKV/incompatible file in the in-app player at Auto. Confirm Direct Play for the MP4s, HLS for the incompatible file, seek/resume, and that a forced failure shows Retry plus VLC/Infuse. Package only if the user asks.

**Watchouts** — Existing schema-15 databases are unchanged. iOS callers still leave `force_hls` false on the first request. Do not add a `.swift` file. Always use GFramekeep in UI copy. No version bump and no packaging scripts were run.

### Video Details Screenshot Sheet full resolution

**Completed** — Video Details now shows the native Screenshot Sheet instead of the capped preview JPEG. Version pins stay 1.0.8 / companion build 1008. Schema stays 15. No installer, patch, or Xcode package was built.

- Root cause: PC Video Details loaded `sheet_preview_rel` / `sheet-image?preview=1` (max 960×3200, JPEG quality 78) and cropped it into a 260px `object-fit: cover` card. On a 2× display that preview was upscaled. iOS Video Details requested `preview=1` and `AuthenticatedRemoteImage` then decoded with the default `maxPixelSize` 420, which shrinks a tall sheet’s longest side to 420px.
- PC Video Details now paints the preview first, then swaps to `/api/videos/{id}/sheet-image` at native pixels. The card is a scrollable full-width sheet. Clicking it or **Viewer (Fit / 100%)** still opens the existing full-size viewer. Videos/Actresses grids keep the lightweight preview.
- iOS Video Details loads `/api/videos/{id}/sheet-image` with `maxPixelSize: nil` and fit layout. Grid cards still use the preview path and 420px decode. No `.swift` file was added.

Touched: `frontend/src/components/VideoDetailView.tsx`, `frontend/src/styles/theme.css`, `frontend/src/test/sheet-details.test.tsx`, `companion/GFramekeep/GFramekeep/Views/CatalogueViews.swift`, `backend/tests/test_ingestion_and_sheets.py`, `backend/tests/test_v112_sheet_details_resolution.py`, `HANDOFF.md`.

**Current state** — New backend test in `test_v112_sheet_details_resolution.py` passed, along with the sheet ingestion checks. Frontend Vitest passed 39 tests. `tsc && vite build` passed. Full backend pytest on this Linux VM: 216 passed, 18 failed, 1 skipped. The failures are the existing VM limits: missing gitignored ONNX/CLIP weights, `h264_nvenc` without CUDA, and a few model-dependent tagging checks. Live preview confirmed the Videos grid still loads the 960×607 preview, Video Details loads the 1952×1234 sheet at `devicePixelRatio` 2, and the Fit/100% viewer reports `1952×1234px`. iOS was not compiled on this VM.

**Next step** — On Windows, open a long video’s Details page and confirm the sheet is sharp, scrollable, and opens in the Fit/100% viewer. Confirm Videos grid cards still load quickly from the preview. Compile the iOS companion and open Video Details on a Retina device. Package only if the user asks.

**Watchouts** — Keep serving and requesting `preview=1` in list/grid views. Video Details must request `/sheet-image` with no preview flag. Do not add a `.swift` file. Always use GFramekeep in UI copy. No version bump and no packaging scripts were run.

### Face Scan exemplars, 512-D backbone, global graph, and calibration

**Completed** — Added cleaner Face Scan exemplars, 512-D primary scoring, optional global graph clustering, and in-app threshold calibration. Version pins stay 1.0.8 / companion build 1008. Schema is 15. No installer, patch, or Xcode package was built.

- Face Scan still detects loosely, but grouping centroids prefer exemplar-quality crops (occlusion, yaw/pitch, sharpness, face size, detector score, and a FIQA-blended quality score). Scene-change and co-star windows add extra samples inside the existing budget and `cancel_check`.
- ArcFace W600K, and AdaFace IR-101 when Ready, are the primary 512-D backbone for retrieval and merge scoring. SFace remains the fallback and a sanity signal. Missing 512-D embeddings backfill from saved crops. Glint360K / ArcFace R100 stays a documented future option.
- AI Settings → Face & Grouping can switch clustering to global graph (mutual-kNN + Chinese Whispers with must-link / cannot-link). Default remains **legacy pairwise**. Provenance rule is `global_graph`.
- Threshold calibration labels Same / Different / Skip pairs, sweeps a DB copy for zero false merges then recall, and can apply or revert persisted thresholds. Schema 15 stores `grouping_calibration_labels`.

Touched: `backend/framekeep/face_quality.py`, `backend/framekeep/face_sampling.py`, `backend/framekeep/graph_cluster.py`, `backend/framekeep/grouping_calibration.py`, `backend/framekeep/grouping.py`, `backend/framekeep/db.py`, `backend/framekeep/config.py`, `backend/framekeep/api.py`, `backend/framekeep/__init__.py`, `backend/framekeep/models_registry.py`, `backend/tests/test_v111_scan_graph_and_calibration.py`, schema assertions, `frontend/src/components/AISettingsView.tsx`, `frontend/src/test/grouping-upgrades.test.tsx`, `README.md`, `HANDOFF.md`.

**Current state** — New backend tests in `test_v111_scan_graph_and_calibration.py` passed (9). Frontend Vitest passed 38 tests. `tsc && vite build` passed. Full backend pytest on this Linux VM: 215 passed, 18 failed, 1 skipped. The failures are the existing VM limits: missing gitignored ONNX/CLIP weights, `h264_nvenc` without CUDA, and a few model-dependent tagging checks. Live preview confirmed clustering-mode highlight, calibration crops, Same/Different/Skip, sweep metrics, and apply/revert.

**Next step** — On Windows with the real catalogue: download AdaFace IR-101 if wanted, run Auto-group once so missing 512-D embeddings backfill, label calibration pairs, apply recommended thresholds if the sweep shows zero false merges, then optionally switch clustering to Global graph and re-run Auto-group. Package only if the user asks.

**Watchouts** — Existing schema-14 databases migrate to 15 on open. Face Scan revision is now `det1102`, so the next scan refreshes sampling. 512-D strong merge floor is 0.54, with SFace sanity 0.42 unless 512-D is at least 0.60. Do not add a `.swift` file. Always use GFramekeep in UI copy. No version bump and no packaging scripts were run.

### Stricter Auto Grouping, Vision veto, and lumped-actress cleanup

**Completed** — Tightened Face Scan grouping so distinct actresses are less likely to be lumped together, and added cleanup tools for already-contaminated actress cards. Version pins stay 1.0.8 / companion build 1008. Schema is 14. No installer, patch, or Xcode package was built.

- Folder/filename corroboration now requires unboosted visual agreement (folder/pattern max ≥ 0.55 / anchor ≥ 0.50, sequence max ≥ 0.52). Folder homogeneity is stricter, and AI Settings → Face & Grouping has a **Folder-assisted grouping** toggle for studio/series libraries.
- 512-D contradiction vetoes fire on lookalike disagreements. Multi-view merges use consensus instead of a single best frame. Anti-chaining, AS-Norm rescue, within-video tracks, and clean-crop gating are stricter. Groups with no clean crops stay unmerged.
- Vision Review can veto borderline accepted geometric/folder merges and persist `vision_veto` exclusions.
- Actress detail adds **Split actress** preview/confirm, per-video centroid similarity with outlier badges, **Not this person**, and merge provenance. Schema 14 stores `grouping_merge_events`.

Touched: `backend/framekeep/grouping.py`, `backend/framekeep/actress_cleanup.py`, `backend/framekeep/db.py`, `backend/framekeep/config.py`, `backend/framekeep/api.py`, `backend/framekeep/__init__.py`, grouping tests, `frontend/src/components/ActressesView.tsx`, `frontend/src/components/AISettingsView.tsx`, `frontend/src/types/index.ts`, frontend tests, `README.md`, `HANDOFF.md`.

**Current state** — New backend tests in `test_v110_grouping_precision_and_split.py` passed. Frontend Vitest passed 37 tests. `tsc && vite build` passed. Full backend pytest on this Linux VM: 206 passed, 18 failed, 1 skipped. The failures are the existing VM limits: missing gitignored ONNX/CLIP weights, `h264_nvenc` without CUDA, and a few model-dependent tagging checks. Live preview confirmed Split actress, outlier badges, Not this person, and the folder-assisted toggle.

**Next step** — On Windows with the real catalogue, turn off Folder-assisted grouping if folders are by studio, rerun Auto-group saved faces, then use Split actress / Not this person on any remaining lumped cards. Package only if the user asks.

**Watchouts** — Existing schema-13 databases migrate to 14 on open. Folder-assisted grouping defaults ON so one-folder-per-actress libraries keep the old helper, but the visual floors are higher. Do not add a `.swift` file. Always use GFramekeep in UI copy. No version bump and no packaging scripts were run.

### GFramekeep 1.0.8 release

**Completed** — Packaged the post-1.0.7 catalogue work: face review queue, pinned anchors, denser Face Scan, Videos tab controls, AI Settings tabs, PC HLS fallback, Continue Watching, and the review-queue/HLS/UX audit fixes. Version pins are 1.0.8 / companion build 1008 / schema 13. Updated `backend/`, `frontend/`, `src-tauri/`, `companion/GFramekeep/`, `scripts/create_patch.py`, `scripts/package_installer.nsi`, `scripts/package_release.py`, `README.md`, `docs/BUILD.md`, `docs/INSTALL_AND_UPDATE.md`, and this handoff. The installer, cumulative patch, Xcode source ZIP, SHA-256 checksums, and release manifest are in `dist/` outside Git. Previous 1.0.7 outputs were saved in `.toolchains/dist-1.0.7/`.

**Current state** — All 216 backend, 36 UI, and 10 Rust tests passed. TypeScript, Vite, and the Tauri release build passed. The executable is `src-tauri/target/release/GFramekeep.exe` (3.76 MB). The isolated clean-PC runtime verified six bundled packs. Packaging wrote:

- `dist/GFramekeep-1.0.8-x64-setup.exe` — 518,528,384 bytes, SHA-256 `988bfa4f2919ac5b59196c0c8be565ac11419e63278a340beed343fa3e51c1f2`
- `dist/GFramekeep-1.0.8-patch.zip` — 2,253,341 bytes, SHA-256 `177b17ec6e2130d93f8c1ec788bb9230c3b7bc8e1ef147952ec22438cb075b85`
- `dist/GFramekeepCompanion-1.0.8-Xcode.zip` — 798,451 bytes, SHA-256 `7b4639337aa8e7c6f62e5366897dd0f8df7feb461d083971e3848977cd120d73`

All three hashes match `dist/RELEASE_CHECKSUMS.txt`, and both ZIPs open. The live 1.0.7 worker on port 18421 and the installed app were left running.

**Next step** — After the user chooses to update, install `dist/GFramekeep-1.0.8-x64-setup.exe` or apply the patch. Then review suggested merges, pin face anchors, hover/select videos, and play a file that falls back from direct play to HLS. Compile the Xcode archive on a Mac before shipping the companion.

**Watchouts** — No live install. The Xcode archive needs a Mac to compile and sign. `hls.js` had to be installed into `frontend/node_modules` because it was listed in `package.json` after the pull. Linker warnings for missing debug symbols were nonfatal.

### Audit fixes for review queue, HLS fallback, and catalogue UX

**Completed** — Manual merges now remap remaining pending review pairs onto the surviving actress, Same person keeps a durable `status='same'` row, and pending suggestions for deleted actresses are pruned. PC playback keeps the live position when direct play falls back to HLS, and a fatal HLS error tears down the player immediately. Videos multi-select clears on filter, batch, and profile changes. Catalogue shortcuts pause while the quick-view drawer is open. Review Queue arrow keys no longer resolve a pair. Hover actions sit in the card body so thumbnail scrub stays usable, Continue Watching bars stay on the thumbnail, the review badge loads on Actresses open, and Job Status lists thumbnail-refresh failures. Version pins stay 1.0.7 / companion build 1007 / schema 13. No installer, patch, or Xcode package was built.

Touched: `backend/framekeep/grouping.py`, `backend/tests/test_v109_grouping_review_and_catalogue_ux.py`, `scripts/eval_grouping_golden.py`, `frontend/src/App.tsx`, `frontend/src/playback.ts`, `frontend/src/components/VideoPlayerModal.tsx`, `frontend/src/components/ActressesView.tsx`, `frontend/src/components/JobStatusView.tsx`, `frontend/src/components/AISettingsView.tsx`, `frontend/src/styles/theme.css`, `frontend/src/test/audit-fixes.test.tsx`, `frontend/src/test/catalogue-ux.test.tsx`, `frontend/src/test/playback.test.ts`, `companion/GFramekeep/GFramekeep/Views/CatalogueViews.swift`, `HANDOFF.md`.

**Current state** — New backend regressions in `test_v109_grouping_review_and_catalogue_ux.py` passed, including schema 12→13 migration, manual-merge remap, `status='same'` durability, orphan pruning, and idempotent re-pin at cap 5. Frontend Vitest passed 36 tests. `tsc && vite build` passed. Full backend pytest on this Linux VM: 194 passed, 21 failed, 1 skipped. The 21 failures are the same VM limits as before: missing gitignored ONNX weights, `h264_nvenc` without CUDA, and two folder-homogeneity grouping checks. Rust and Xcode were not built.

**Next step** — On Windows, merge two actresses that still have another pending suggestion and confirm the remaining pair stays reviewable. Play an H.264 file, force a direct-play error mid-video, and confirm HLS resumes at the live position. Select videos, change a filter, and confirm the batch bar clears. Package only if the user asks.

**Watchouts** — Schema stays 13. Existing schema-13 databases do not gain new foreign keys; pending orphan cleanup runs in merge, prune, and sheet-only actress deletes. Closed Same / Different / Skip rows are kept so Auto Grouping cannot reopen them. Do not add a `.swift` file. Always use GFramekeep in UI copy. No version bump and no packaging scripts were run.

### AI Settings compact status, sub-tabs, and inline pack downloads

**Completed** — AI Settings is no longer a single long scroll. A compact status strip shows detected GPU/VRAM, ready-pack count, installed model disk size, Apply recommended setup, and an Updates available pill when packs need updates. How each feature uses these settings lives in a collapsible How it works drawer. Three sub-tabs split Auto-Tagging (tagger + Catalogue Analysis), Face & Grouping (co-star toggles, Vision Review preset cards, advanced pipeline), and Models & Storage (folder, 24h auto-update, Local Model Packs). Missing-pack warnings include an inline Download pack button. Setting keys, hydration guard, and download/update APIs are unchanged. Version pins stay 1.0.7. No installer, patch, or Xcode package was built.

Touched: `frontend/src/components/AISettingsView.tsx`, `frontend/src/styles/theme.css`, `frontend/src/test/ui.test.tsx`, `HANDOFF.md`.

**Current state** — Frontend Vitest passed 32 tests. `tsc && vite build` passed. A local Vite + worker preview confirmed the status strip, three tabs, How it works drawer, preset cards, and inline Download pack buttons. Backend, Rust, and Xcode were not rebuilt. This Linux VM still cannot load gitignored ONNX packs or compile the Windows/macOS shells.

**Next step** — Open AI Settings on Windows, confirm the status strip and three tabs, apply recommended setup, download a missing pack from an inline warning, and run Catalogue Analysis from the Auto-Tagging tab. Package only if the user asks.

**Watchouts** — Apply recommended setup still enables `use_vision_for_faces` only when the multi-model pack, runtime, and 10+ GB VRAM rule (or the backend `recommended_use_vision_for_faces` flag) say so. Hydration still waits for `initialized` before any PUT. Do not add a `.swift` file. Always use GFramekeep in UI copy. No version bump and no packaging scripts were run.

### Face review queue, pinned anchors, and Videos tab catalogue UX

**Completed** — Auto Grouping now keeps a review queue of borderline pairs, named actresses can pin up to 5 anchor face crops, Face Scan samples more densely around clear frontal windows, and the Videos tab has filter counts, hover scrubbing, multi-select, keyboard navigation, and a quick-view drawer. Schema is 13. Version pins stay 1.0.7 / companion build 1007. No installer, patch, or Xcode package was built.

- Schema 13 adds `borderline_suggestions` and `actress_anchor_faces`. Auto Grouping records near-threshold or conservatively held pairs that are not hard exclusions. `GET /api/actresses/suggested-merges` lists pending pairs with crops, names, video counts, score, and reason. Resolving **Same person** uses the existing manual merge, **Different** writes a `manual_separation`, and **Skip** hides the pair so a later run does not reopen it.
- Pinned anchors are stored per actress and weighted highest when Auto Grouping builds the centroid. Locked portraits and manual separations are unchanged. The portrait chooser in Actresses can pin or unpin a scan crop, capped at 5.
- Face Scan still covers the coarse timeline, then samples up to 8 extra frames around sharp frontal hits and skips dark or blurry frames. The `sheet_only` path, `cancel_check`, and the 16-exemplar cap are unchanged.
- `scripts/eval_grouping_golden.py` copies a catalogue DB, optionally runs Auto Grouping on the copy, and reports pairwise precision, recall, F1, false merges, and missed pairs from a JSON or CSV golden set. Example: `python scripts/eval_grouping_golden.py --db path/to/catalogue.db --golden labels.json`.
- Videos tab: sort direction sits inside the sort control, active filter chips show a live result count, cards scrub across generated preview frames, hover actions cover Play / Sheet / Watched / rating, multi-select has a bottom batch bar, and arrow keys plus Enter / Space / S / 1–5 work when focus is not in a field. Enter opens a quick-view drawer that can expand to full Video Details.

Touched: `backend/framekeep/__init__.py`, `backend/framekeep/db.py`, `backend/framekeep/grouping.py`, `backend/framekeep/api.py`, `backend/tests/test_v109_grouping_review_and_catalogue_ux.py`, schema assertions in `backend/tests/test_v029_visual_ensemble_and_graph.py`, `backend/tests/test_v102_whole_app_integration_audit.py`, `backend/tests/test_v103_round2_audit_fixes.py`, `backend/tests/test_v104_face_scan_and_grouping_audit.py`, `scripts/eval_grouping_golden.py`, `frontend/src/App.tsx`, `frontend/src/components/ActressesView.tsx`, `frontend/src/components/Modals.tsx`, `frontend/src/components/VideoHoverThumb.tsx`, `frontend/src/components/VideoQuickDrawer.tsx`, `frontend/src/styles/theme.css`, `frontend/src/types/index.ts`, `frontend/src/test/catalogue-ux.test.tsx`, `README.md`, `HANDOFF.md`.

**Current state** — New backend tests in `test_v109_grouping_review_and_catalogue_ux.py` passed (6), along with schema checks and the HLS/Continue Watching tests. Frontend Vitest passed 30 tests. `tsc && vite build` passed. Full backend pytest on this Linux VM: 190 passed, 21 failed, 1 skipped. The failures match the previous VM limits: missing gitignored ONNX weights, HLS tests that call `h264_nvenc` without `libcuda.so.1`, plus two folder-homogeneity grouping checks that also fail on the pre-change grouping module here. Rust and Xcode were not built.

**Next step** — On Windows, run Auto-group saved faces, open **Review suggested merges**, and confirm Same person / Different / Skip. Pin two crops on a named actress and rerun grouping. Hover a video card, multi-select, and use the batch bar. Run the golden eval script against a disposable copy of a real catalogue. Re-run the full backend suite on the Windows machine that has the ONNX weights and NVENC. Package only if the user asks.

**Watchouts** — This Linux VM cannot load the gitignored ONNX packs, cannot encode with NVENC, and is not a Windows Tauri or macOS Xcode build machine. Do not add a `.swift` file. Keyboard ratings map 1 Kinda Bad, 2 Decent, 3 Pretty Good, and 4 or 5 Best, because the catalogue has four named ratings. The golden eval script copies the database and never writes the source file. No version bump and no packaging scripts were run.

### PC HLS fallback, Continue Watching, and folder/actress thumbnail refresh

**Completed** — Three catalogue improvements on top of 1.0.7. Version pins stay 1.0.7 / companion build 1007 / schema 12. No installer, patch, or Xcode package was built.

- PC playback in `frontend/src/components/VideoPlayerModal.tsx` tries direct play for H.264, and uses the existing HLS pipeline for HEVC/AV1 or after a direct-play error. `force_hls` on `POST /api/videos/{id}/stream-url` (`backend/framekeep/streaming.py`, `backend/framekeep/api.py`) negotiates H.264 fMP4 and skips Direct Play. `hls.js` is loaded only when that fallback starts. The video element still writes `PUT /api/videos/{id}/playback`, so watch progress survives an app restart. **Open in media player** stays on the player bar if HLS also fails or the user wants the OS player.
- Continue Watching is a catalogue view on PC and iOS. `GET /api/videos?continue_watching=true` (or `sort_by=continue_watching`) keeps videos with `playback_position_sec >= 5` and orders them by `playback_updated_at`. Positions under 5 seconds, or in the last 12 seconds / 96% of duration, are still stored as 0 and do not appear. Cards on PC (`WatchProgressBar`) and iOS (`WatchProgressBar` in `CatalogueViews.swift`, including actress video cards) draw a thin progress bar only for a resumable position.
- `POST /api/thumbnails/refresh` with `source_id` or `actress_id` runs a `thumbnail_refresh` job. It calls `refresh_thumbnails_batch` in `backend/framekeep/thumbnails.py`, which reuses `generate_thumbnails_for_video` (face-aware sampling, scoring, duplicate skip). A locked main thumbnail is restored if generation replaces or unlocks it. The job summary reports `refreshed`, `skipped_locked`, and `failed`. PC Folders and actress details, and the iOS folder list and actress detail, start that job. Job Status labels it Refresh Thumbnails.

Touched: `backend/framekeep/api.py`, `backend/framekeep/streaming.py`, `backend/framekeep/thumbnails.py`, `backend/tests/test_v108_hls_continue_thumbnails.py`, `frontend/src/playback.ts`, `frontend/src/components/VideoPlayerModal.tsx`, `frontend/src/components/WatchProgressBar.tsx`, `frontend/src/App.tsx`, `frontend/src/components/ActressesView.tsx`, `frontend/src/components/FoldersView.tsx`, `frontend/src/components/JobStatusView.tsx`, `frontend/src/styles/theme.css`, `frontend/src/test/playback.test.ts`, `frontend/src/test/ui.test.tsx`, `frontend/package.json`, `companion/GFramekeep/GFramekeep/Models/Models.swift`, `companion/GFramekeep/GFramekeep/Networking/CompanionCacheStore.swift`, `companion/GFramekeep/GFramekeep/Views/CatalogueViews.swift`, `companion/GFramekeep/GFramekeep/Views/ActressAndMediaViews.swift`.

**Current state** — New backend tests in `test_v108_hls_continue_thumbnails.py` passed (4) along with `test_v107_playback_resume.py`. Frontend Vitest passed 28 tests. `tsc && vite build` passed; HLS is a separate chunk. A full backend run on this Linux VM was 184 passed, 21 failed, 1 skipped. The failures are the existing ONNX-weight tests (weights are gitignored) and HLS encode tests that hardcode `h264_nvenc` (this VM has no CUDA/`libcuda.so.1`). They are not from this change. Rust tests were not executed here. Cargo 1.83 cannot parse the current crate index (`edition2024` on `atk`), and this VM is not a Windows Tauri build machine. iOS was not compiled.

**Next step** — On Windows, play an HEVC or AV1 file in GFramekeep and confirm it stays in the app via HLS, then quit and reopen to confirm resume. Confirm H.264 still direct-plays, and that **Open in media player** still works. Open Continue Watching after leaving a video past 5 seconds. Run Refresh thumbnails on one folder and one actress and confirm a locked main thumbnail does not change. Compile the companion in Xcode. Re-run the full backend suite on the Windows machine that has the ONNX weights and NVENC. Package only if the user asks.

**Watchouts** — This Linux VM cannot compile the Xcode companion or the Windows Tauri shell. Cargo 1.83 fails before the Rust tests compile because the crate index now requires `edition2024`. It also cannot load the gitignored ONNX packs. `h264_nvenc` encode tests fail here because FFmpeg is built with NVENC but `libcuda.so.1` is missing. Do not add a new `.swift` file; the Xcode project is still 17 Swift files. Batch refresh re-locks and restores the main thumbnail that was locked when that video's refresh started, including when generation clears the lock. Continue Watching uses the same 5-second and near-end rule as 1.0.7. iOS callers must leave `force_hls` false so Direct Play and HEVC/AV1 stay available. No version bump and no packaging scripts were run.

### GFramekeep 1.0.7 release

**Completed** — Packaged Face Scan face thumbnails, Video Details thumbnail cleanup, Screenshot Sheet-only media, and persistent watch resume. Version pins are 1.0.7 / companion build 1007 / schema 12. Updated `backend/`, `frontend/`, `src-tauri/`, `companion/GFramekeep/`, `scripts/create_patch.py`, `scripts/package_installer.nsi`, `scripts/package_release.py`, `README.md`, `docs/BUILD.md`, `docs/INSTALL_AND_UPDATE.md`, and this handoff. The installer, cumulative patch, Xcode source ZIP, SHA-256 checksums, and release manifest are in `dist/` outside Git. Previous 1.0.6 outputs were saved in `.toolchains/dist-1.0.6/`.

**Current state** — All 202 backend, 23 UI, and 10 Rust tests passed. TypeScript, Vite, and the Tauri release build passed. The executable is `src-tauri/target/release/GFramekeep.exe` (3.59 MB). The isolated clean-PC runtime verified six bundled packs. Packaging wrote:

- `dist/GFramekeep-1.0.7-x64-setup.exe` — 518,336,127 bytes, SHA-256 `e001c3a3d4745a34e66a1336a647aee6792fbe170384b95293f22fa55ed09abc`
- `dist/GFramekeep-1.0.7-patch.zip` — 2,072,263 bytes, SHA-256 `a28d934b73975ab4079bcd271f7c9f2ec0402d546aa1ee877a559c4e0c8cf609`
- `dist/GFramekeepCompanion-1.0.7-Xcode.zip` — 796,691 bytes, SHA-256 `78b45ce72f59d2f8f5e74694ce98e4ea2d0b4ec3f36cc5f5463b2fa927b7dea4`

The live 1.0.6 worker on port 18421 and the installed app were left running.

**Next step** — After the user chooses to update, install `dist/GFramekeep-1.0.7-x64-setup.exe` or apply the patch, then run Face Scan and confirm Video Details gains the scanned face frames. Play a video, quit, and reopen to confirm resume. Compile the Xcode archive on a Mac before shipping the companion.

**Watchouts** — No push or live install. The Xcode archive needs a Mac to compile and sign. WebView2 may fail HEVC/AV1 direct play; the PC player then offers Open in media player, which cannot report position. Positions under 5 seconds or in the last 12 seconds / 96% of duration start the next play from the beginning. Linker warnings for missing debug symbols were nonfatal.

### Face Scan thumbnails and watch-progress resume

**Completed** — Face Scan now snaps Video Details face thumbnails from the same frame timestamps it already sampled. PC and iOS remember watch position in the PC catalogue so the next play resumes there after an app restart.

- `backend/framekeep/thumbnails.py` parses Face Scan `source_ref` values such as `13.7s`, extracts those frames, crops face-oriented candidates, skips near-duplicates, and leaves a locked thumbnail unchanged. `backend/framekeep/grouping.py` runs that refresh after a full scan, a sheet-only scan, and a skipped already-scanned video so existing libraries update.
- Schema 12 adds `videos.playback_position_sec` and `playback_updated_at`. `PUT /api/videos/{id}/playback` stores the position and clears resume below 5 seconds or near the end. PC Play opens `frontend/src/components/VideoPlayerModal.tsx`; the OS media player remains available as a fallback. iOS `VideoPlayerSheetView` loads the saved position, seeks on ready, and writes progress while playing, on pause/background, and on close.
- Added `backend/tests/test_v107_playback_resume.py` and Face Scan thumbnail coverage in `backend/tests/test_v107_video_details_thumbnails.py`. Schema assertions now expect 12.

**Current state** — All 202 backend, 23 UI and 10 Rust tests passed before packaging. An isolated Default-profile worker confirmed the `0:14` Face Scan thumbnail and resume at `0:40` after a worker restart.

**Next step** — Use the 1.0.7 installer or patch above.

**Watchouts** — iOS sources were edited but not compiled on this Windows machine.

### Video Details face thumbnails and Screenshot Sheet

**Completed** — Video Details no longer lists near-duplicate face thumbnails, the first automatic pick prefers a readable face crop, and the Cover slot is gone. Screenshot Sheet is the only secondary media panel on PC and iOS.

- In `backend/framekeep/thumbnails.py`, initial sampling now covers 12 timeline neighborhoods, keeps up to 8 unique crops, scores no-face frames below usable portraits, and writes a 16:9 face-centered crop. Candidate generation and Find Better skip close timestamps and visually identical crops. Locked regenerations replace the candidate list without unlocking the chosen thumbnail. Find Better keeps walking the unexplored grid when a batch yields only duplicates.
- `GET /api/videos/{id}` in `backend/framekeep/api.py` hides remaining stored duplicates so existing libraries clean up in Video Details without a rescan.
- `frontend/src/components/VideoDetailView.tsx` and `companion/GFramekeep/GFramekeep/Views/CatalogueViews.swift` keep Screenshot Sheet actions and drop Cover, AI Cover, Still, and Use frame. Catalogue cards can still show a sheet or still preview.
- Added `backend/tests/test_v107_video_details_thumbnails.py`. Updated scan candidate-count checks and the Video Details UI tests.

**Current state** — All 199 backend, 22 UI and 10 Rust tests passed. TypeScript and Vite production builds passed. An isolated Default-profile worker on port 18422 scanned a disposable `testsrc2` clip: Video Details showed Screenshot Sheet only, Face Thumbnails with two unique timestamps, Find Better exhausted without adding duplicates, sheet viewer opened, and selecting the second candidate locked the main thumbnail. The live 1.0.6 worker on port 18421 and the installed app were left running.

**Next step** — Open a few real Video Details pages after this source worker is running. Existing duplicate rows disappear on open. A poor stored main thumbnail updates after Find Better or an unlocked rescan. Package only after the user asks.

**Watchouts** — No commit, push, version bump, live install, or Super User library open. iOS sources were edited but not compiled on this Windows machine. `AGENTS.md` was already dirty and was left untouched. Synthetic `testsrc2` frames look alike, so Find Better can exhaust without adding a new crop.

### GFramekeep 1.0.6 release

**Completed** — Packaged both Actress Auto Grouping audits below. Updated version metadata and checks in `backend/`, `frontend/`, `src-tauri/` and `companion/GFramekeep/` (build 1006). Updated `scripts/create_patch.py`, `scripts/package_installer.nsi`, `scripts/package_release.py`, `README.md`, `docs/BUILD.md`, `docs/INSTALL_AND_UPDATE.md`, `docs/BENCHMARK_RESULTS.json` and this handoff. The installer, cumulative patch, Xcode source ZIP, SHA-256 checksums and release manifest are in `dist/` outside Git. Previous 1.0.5 outputs were saved in `.toolchains/dist-1.0.5/`.

**Current state** — All 193 backend, 22 UI and 10 Rust tests passed. TypeScript, Vite and Tauri release builds passed. The executable reports 1.0.6. The isolated runtime verified six bundled packs and returned HTTP 200 with version 1.0.6 at `/api/health`. All three package hashes and both ZIP integrity checks passed. The patch upgraded disposable copies of the affected 1.0.4 and 1.0.5 files to match the new stage and reported `already_applied` on repeat.

**Next step** — After the user chooses to update, verify repeat grouping and manual corrections on a disposable representative catalogue in both profile modes. See the audit notes below for specific cases.

**Watchouts** — No push, live install or live library changes. The Xcode archive needs a Mac to compile and sign. Existing Python deprecations and linker warnings for missing debug symbols were nonfatal. NSIS required running `scripts/package_release.py --skip-stage` outside the sandbox after Windows error 623. Earlier audit and package sections describe historical states.

### Actress Auto Grouping audit, round 2

**Completed** — This pass builds on the uncommitted round 1 work below.

- In `backend/framekeep/grouping.py`, named groups can use a representative pose near the automatic cover. Borderline matches require support from distinct videos already matched directly. Locked portraits, explicit references, locked credits and contradictory model evidence constrain these decisions. Large unnamed groups check the retained video first and search alternatives in blocks of 128.
- Saved tracks must agree across every pair before combining within a video. A tracking sequence cannot override dissimilar faces or separate saved owners on sheet refresh. Uploaded references help keep the correct subject during co-star splits. A primary lock protects its owner without turning every co-star into a trusted example.
- Rescans match prior identities with manual separations and locked covers using the available models. Partial refreshes retain same-frame exclusions between surviving tracks, even when the original shared frame was discarded. Cleanup preserves locked portraits. Primary credit now ranks qualifying tracks and only writes changed appearances.
- Model backfill checks the dedicated AdaFace and W600K fields. Legacy ArcFace or CLIP can fill missing observations and reference faces even when role or occlusion inference is active.
- Added 10 regression tests in `backend/tests/test_v0301_grouping_audit_fixes.py`. Extended the real model repeat check in `backend/tests/test_grouping_and_benchmarks.py` and the partial rescan test in `backend/tests/test_v104_face_scan_and_grouping_audit.py`. The suite regenerated `docs/BENCHMARK_RESULTS.json`. Updated `HANDOFF.md`. The changes in `backend/framekeep/api.py` are from round 1.

**Measurements against round 1** — Four passes over 400 cached Olivetti faces in temporary databases, with and without CLIP, using either no names or one named example per person, produced the same 1,766 true pairs on pass one and 1,775 of 1,800 from pass two onward, with zero false pairs. On runs three and four the named fixture went from 13 splits and 13 remerges with 1,043 SQLite row changes per run to zero for each. The unnamed fixture went from 800 row changes to zero. A separate check on 2,000 complete W600K observations with a stub engine went from 2,000 crop loads and 2,000 writes to zero of each. Peak traced memory for auditing one synthetic 1,600-video group with a cover fell from 70.78 to 15.24 MiB. Neither version split that group.

**Current state** — All 193 backend tests passed in 138.56 seconds with existing pytest-asyncio and Starlette warnings. All 22 UI tests and the TypeScript/Vite production build passed. The suite's 15,024-group benchmark recovered all 4,000 planted pairs with zero false pairs in 8.601 seconds, using 101.25 MiB peak traced memory.

**Next step** — Before packaging, run the source worker on a disposable copy of a representative catalogue in each profile mode. Compare owners and exclusions after a sheet refresh, a forced rescan and repeated Auto-group runs. Include manual separations, locked portraits, mixed co-stars and partially populated models.

**Watchouts** — No live profile or installed app was changed. These benchmarks do not establish real catalogue accuracy. The cached fixture still missed 25 true pairs. The first two passes can differ as newly merged groups supply additional evidence. Both rounds remain local and uncommitted on `6d285ed`. No version, schema or release artifact changes.

### Actress Auto Grouping audit after 1.0.5, round 1

**Completed** — The working tree extends `6d285ed`. These changes are local and uncommitted. The 1.0.5 packages and installed app are unchanged.

- In `backend/framekeep/grouping.py`, a shared video no longer counts as independent filename or folder evidence. An opposing co-star role estimate blocks borderline matches while allowing strong SFace evidence. Same-frame and manual exclusions still take priority. Multiple co-stars can separate in one pass, and splits transfer original same-frame constraints even when the corresponding frames were discarded by the exemplar cap.
- The saved-face audit checks each available model independently for protected identities and keeps unnamed matches supported by both AdaFace and W600K. Sheet promotion checks exclusions and role conflicts. Grouping checks constraints again at merge time, reports committed merges and actual vision calls, and rolls back an interrupted audit transaction.
- Candidate retrieval now filters entire similarity blocks before selecting neighbors and includes three-exemplar cases. The scorer reuses rival decisions, computes cohort statistics in batches, and avoids retaining full scores for vetoed pairs. Saved observations are decoded only where needed during the audit and consolidation.
- In `backend/framekeep/api.py`, choosing an existing co-star changes the primary credit while retaining both face tracks. Moving a track transfers its same-frame constraints for that video only.
- Added 11 regression tests in `backend/tests/test_v0301_grouping_audit_fixes.py`. The scale test regenerated `docs/BENCHMARK_RESULTS.json`. This handoff records the measurements and release boundary.

**Measurements** — With one OpenBLAS thread, the same 15,024-group fixture took 19.315 seconds on `6d285ed` and 8.491 seconds during the audit. Peak traced memory fell from 220.76 to 101.24 MiB. Both runs found all 4,000 planted pairs with zero false pairs. Both versions also recovered 1,766 of 1,800 pairs with zero false pairs on 400 cached Olivetti embeddings, with or without CLIP. The tracked JSON records the latest suite run, whose elapsed time varies.

**Current state** — Full backend pytest passed all 183 tests in 140.60 seconds with the existing pytest-asyncio and Starlette deprecation warnings. All 22 desktop UI tests and the TypeScript/Vite production build passed. The final suite measured 8.794 seconds and 101.25 MiB on the 15,024-group fixture. Scores matched the release on 1,000 randomized multi-model pairs.

**Next step** — Run Auto-group saved faces twice on a disposable copy of a representative library using the source worker. Check multipart videos, co-stars, manual moves and partial model coverage. Compare actual assignments and split/merge counts between runs before packaging.

**Watchouts** — No live profile was regrouped. Synthetic and cached face results do not establish accuracy on the user's catalogue. Cancellation rolls back the active audit. Later stages retain already committed work, including completed merge batches. Rerun Auto-group to finish after a cancellation. Version pins, schema, release artifacts and companion sources are unchanged.

### Packaged baseline

**Local baseline** — The first commit on `master` was `82f4d17`, “Initial baseline before multi-agent workflow” (145 files). Git has no configured remote. The baseline includes the catalogue search and model setup fixes described in section 3.

**Release** — Packaged artifacts in `dist/` are version **1.0.5** (companion build **1005**, database schema **11**). The currently installed PC app is still **1.0.4** at `%LOCALAPPDATA%\Programs\GFramekeep` and was left unchanged. Apply `dist/GFramekeep-1.0.5-patch.zip` or run `dist/GFramekeep-1.0.5-x64-setup.exe` after quitting that app.

**Packaged changes** — Version pins are 1.0.5 / 1005. Actress Auto Grouping keeps FC2 multipart IDs when a part suffix follows the catalog number, keeps unnamed folder/filename-corroborated groups across a second auto-group, and counts `videos_reassigned` from actual primary-actress changes. After the folder/face/grouping/tagging audit and a second optimization pass, Folder Scanning relinks a moved or renamed file when one surviving copy uniquely matches size and quick hash, metadata tags ignore generic filename tokens such as `pro` and `finish`, analysis prunes stale metadata tags, CLIP scores every sampled frame, Face Scan skips regrouping when no video needed a new scan, and iOS Job Status shows analysis failures and scan warnings. Config schema 3 still migrates an existing `multi-model-vision` tagger to CLIP once.

**Other agents** — After the baseline commit, git contains `1a624f8` “Antigravity: finished auth screen” (`HANDOFF.md` only) and `de4a001` AdaFace/StashTag SHA-256 pin fix. The four tracked `init*.mp4` files are untouched. The 1.0.5 version bump, grouping audit, packaging edits, tagging-default changes, and both feature audits are committed on `master` and included in the `dist/` packages.

**Next task** — The user can install the rebuilt 1.0.5 package or apply the patch. Live `config.json` still has `selected_tagger=multi-model-vision` until the updated worker starts and runs the schema 3 migration. The auth-screen claim is still unverified.

### Verification on Windows

| Check | Result | When |
| --- | --- | --- |
| Full backend suite | 172 passed | This 1.0.5 package |
| Desktop UI | 22 tests passed, TypeScript and Vite production build passed | This 1.0.5 package |
| Native Windows shell | 10 Rust tests passed; release `GFramekeep.exe` is 1.0.5 | This 1.0.5 package |
| Clean-PC staging | `CLEAN_PC_RUNTIME_OK`; staged worker `/api/health` returned `1.0.5` | This 1.0.5 package |
| Patch against a copy of the installed 1.0.4 tree | Applied to 1.0.5, then reported already applied on the second run | This 1.0.5 package |
| Live AdaFace / StashTag download | Both packs reached Ready with the corrected file SHA-256 | Previous update |
| Live Super User grouping | 1,034 videos; last auto-group examined 3,449 groups in ~3 minutes, then split 953 and merged 600 | Installed 1.0.4 worker, before this package |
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
├── packaging\staging\            Self-contained clean-PC staging dir (GFramekeep-1.0.5)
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
  - `_FC2_RE` accepts part suffixes such as `FC2-PPV-1234567_7`. Step B keeps unnamed pairs that clustering would merge by filename or folder corroboration. `videos_reassigned` counts videos whose primary actress actually changed.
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

## 2. Completed & What's Working (`GFramekeep 1.0.5` / Build `1005` / Schema `11`)

Version 1.0.5 packaging is complete: Windows installer, cumulative patch for the installed 1.0.4 app, and ready-to-compile Xcode project ZIP. These packages include the tagging defaults and both feature audits.

### Packaged 1.0.5 verification results
| Suite / Check | Result | Notes |
| --- | --- | --- |
| **Backend pytest** (`backend/tests`) | **172 passed, 1 warning** (`158.18s`) | Includes `test_v105_feature_audit_fixes.py` and `test_v105_round2_audit_fixes.py`. |
| **Frontend Vitest + Vite build** | **22/22 passed**, build OK | `tsc && vite build` produced `frontend/dist/` with `index-DOEj7pex.js`. |
| **Tauri Rust** (`build_tauri.ps1 -RunTests -Release`) | **10 passed**, `GFramekeep.exe` **3.59 MB**, FileVersion **1.0.5** | Embeds `index-DOEj7pex.js`. |
| **iOS Companion static check** | **MARKETING_VERSION 1.0.5 / CURRENT_PROJECT_VERSION 1005** in all 4 configs | ZIP contains the 17 Swift files and the new activity chips. |
| **Clean-PC staging and live launch** | **`CLEAN_PC_RUNTIME_OK`** and **`LIVE_EXE_WORKER_OK` version `1.0.5`** | Isolated staged runtime; installer was not split into 30 MB parts. |
| **Patch simulation** | Copy of installed 1.0.4 files updated 10 files and reported `already_applied` on the second run | Patch payload matches the staged bundle. Live install was not modified. |
| **Generated-media scan / tag / face** | Cross-source move kept the same video id; duplicate survivor relinked; stale `Hardcore` metadata was pruned; empty face scan skipped grouping | Isolated temp library |
| **Live Vision Review** | Qwen2.5-VL, MiniCPM-V 4.5, and Qwen3.5-9B returned usable match / no_match JSON on Olivetti pairs | Round-1 live check; MiniCPM product path still disables thinking, allows 1024 tokens, and falls back to reasoning JSON |

### Packaged Release Artifacts (`F:\FramekeeperG\dist\`)
Verified against [`dist/RELEASE_CHECKSUMS.txt`](dist/RELEASE_CHECKSUMS.txt) and [`dist/RELEASE_MANIFEST.json`](dist/RELEASE_MANIFEST.json):

| Artifact | Size | SHA-256 |
| --- | --- | --- |
| `dist/GFramekeep-1.0.5-x64-setup.exe` | `518,364,332` B (494.35 MB) | `e5ac61e3886d39ca2c099a29de95523c8d320dd122db8a27a92cd5bd3d7b14b9` |
| `dist/GFramekeep-1.0.5-patch.zip` | `2,066,868` B (24 files) | `26f97210a39bd2938d6d3e86c91b37925c93391ba0f444382350f7563b80dd61` |
| `dist/GFramekeepCompanion-1.0.5-Xcode.zip` | `797,309` B | `71583de3f1a1db1f2e9a5b4ad6a603259e384b07a74f4bb9751d882415cbe307` |

---

## 3. Changes included in 1.0.5

### Actress Auto Grouping audit

- Live Super User grouping on the installed 1.0.4 worker was functional but unstable: consecutive auto-group runs kept splitting about 900 groups and merging about 600, with 0 named actresses and heavy singleton fragmentation. A folder face scan of the 1,034-video library was in progress during the audit.
- `backend/framekeep/grouping.py` treated `FC2-PPV-1234567_7` as release `hhd-800` because the FC2 regex required a trailing word boundary and the downloader prefix matched the studio-code pattern. Unsuffixed and part files of the same title therefore failed multipart matching, while different FC2 part files in one folder could look like the same release.
- Unnamed folder-assisted merges were split by Step B on the next auto-group, then merged again. A throwaway 3-video folder fixture reproduced that churn; after the Step B corroboration keep, the second run reported `groups_split=0` and `groups_merged=0`.
- `videos_reassigned` counted every video in a changed group. It now counts primary-actress changes only.
- Last live auto-group had Vision Review enabled, but llama-server returned an empty body (`Expecting value: line 1 column 1`) and grouping continued without VLM help. AdaFace was not in the live face stack.
- Regression coverage is in `backend/tests/test_grouping_and_benchmarks.py` and `backend/tests/test_v0301_grouping_audit_fixes.py`.

### Catalogue search and retry

- `backend/framekeep/db.py` and `backend/framekeep/api.py` use Unicode case folding and NFC normalization across SQLite and SQLCipher. Both lists match literal `_` and `%`, names, aliases and displayed labels such as `Unidentified #3`. Keyword filters use the same normalization. Schema 11 is unchanged.
- `frontend/src/App.tsx`, `frontend/src/components/ActressesView.tsx`, `frontend/src/components/CatalogueStatus.tsx` and `frontend/src/api/cache.ts` distinguish loading, empty results, failures and cached results. Retry retains the current query. Changing searches cancels prior requests and prefetches.
- Regression coverage lives in `backend/tests/test_catalogue_search.py` and `frontend/src/test/ui.test.tsx`.

### Model setup and packaging

- `scripts/download_bundled_models.py` verifies replacements against the backend registry and writes the six-pack manifest atomically. `scripts/package_release.py` validates the bundle before replacing a stage and checks the manifest again when reusing a stage. See `backend/tests/test_bundled_models.py`.
- Git tracks the [model manifest](models_bundled/bundled_manifest.json), CLIP vocabulary NPZ, fonts and licenses. `.gitignore` excludes the seven ONNX weights, staged FFmpeg and llama.cpp runtimes, and generated Python package metadata.
- The isolated Windows runtime returned `CLEAN_PC_RUNTIME_OK`. A temporary restore using local copies of the real weights repaired a partial manifest. A second run reused the cache. Live downloads and fresh CLIP vocabulary generation remain unverified.
- `README.md`, `docs/BUILD.md`, and `docs/INSTALL_AND_UPDATE.md` describe 1.0.5. Version pins in the backend, frontend, Tauri shell, NSIS script, companion project, and packaging scripts match 1.0.5 / 1005.

### Multi-LLM tagging defaults

- Live AI Settings on this PC still use `selected_tagger=multi-model-vision`, `review_mode=selective`, and `use_vision_for_faces=true` because the installed 1.0.4 worker has not been replaced. All six VLM files remain in `F:\Offline AI LLM Models\multi-model-vision` (~17.5 GB). StashTag and AdaFace are not installed. CLIP and Adult-content ViT are installed.
- Source now treats the 3-step pack as grouping review. `detect_hardware()` recommends `clip-vit-b32` on every VRAM tier. Apply recommended setup also enables `use_vision_for_faces` and `combine_adult_with_clip`. Adult style prefers StashTag, then Adult-content ViT. The VLM pack remains selectable under optional review tagging.
- Config schema 3 migrates `selected_tagger=multi-model-vision` to `clip-vit-b32` once, then leaves a later manual VLM tagging choice in place. Face Scan still does not call llama-server. Auto Grouping still reviews at most 40 borderline pairs and only adds merges on `match` ≥ 0.72.
- PC copy lives in `frontend/src/components/AISettingsView.tsx`. Companion copy lives in `companion/GFramekeep/GFramekeep/Views/CatalogueViews.swift`. Regression coverage is in `backend/tests/test_v100_ai_settings_audit_fixes.py`, `backend/tests/test_v0293_adult_tagging_and_audit.py`, and `frontend/src/test/ui.test.tsx`.

### Folder scan, face scan, grouping, and tagging audit

- Folder Scanning ingested generated 122-second videos, skipped nothing unexpected, and refreshed sidecars. A renamed file previously became a new row while the old path was marked missing. Scan now relinks when exactly one vanished catalogue row shares size and quick hash, and Job Status shows the relink count.
- Metadata tagging previously matched the source-root path, so a library under `Adult Videos\Studio\General` tagged every file Explicit, Professional, and General. Matching now uses the filename plus folders relative to the source root. Canonical labels such as `Explicit` no longer collapse to `Hardcore`.
- Face Scanning on Olivetti stills found faces and stored embeddings. A second scan of already scanned videos now reports this-run detections (`0`) instead of the catalogue-wide total. Face Scan still does not call llama-server.
- Auto Grouping merged the two same-identity Olivetti videos and left the other identity separate. Live Vision Review on this PC works: Qwen2.5-VL and Qwen3.5 returned JSON in `content`; MiniCPM-V 4.5 sometimes spent `max_tokens=512` on `reasoning_content` and left `content` empty. `query_vision` now turns thinking off, raises the budget to 1024, and parses reasoning JSON if needed. Failed review batches now set `vision_warning` instead of reporting a successful unused review. If Vision Review is enabled but the pack is not ready, grouping records that warning.
- Auto Tagging with CLIP analyzed the generated catalogue. Switching taggers now replaces leftover visual tags while keeping manual tags. CLIP pairing for StashTag / Adult-content ViT samples frames across the clip instead of only the first five. Lightweight ImageNet taggers no longer default unmapped classes to Indoor.
- AI Settings on PC and iOS now explain the four features, keep Grouping Vision Review Mode in the grouping panel, and make Apply recommended setup enable Vision Review only when the pack, runtime, and 10+ GB VRAM are available.
- Live installed config is still schema 2 with `selected_tagger=multi-model-vision`. `F:\Offline AI LLM Models\Framekeep-weights` still holds six hash-named GGUF files whose sizes match the VLM pack; they were left untouched. Regression coverage is in `backend/tests/test_v105_feature_audit_fixes.py` and `frontend/src/test/ui.test.tsx`.

### Round-2 optimization and bug-fix audit

- Generic filename tokens were tagging ordinary clips: `pro_res_clip.mp4` became Professional, `finish_clip.mp4` became Cumshot, `cam_001.mp4` became Webcam, and similar short synonyms. Those synonyms were removed. Metadata matching now uses precompiled patterns, and incremental scan skips metadata writes when the stored filename tags already match.
- Analysis previously left stale metadata tags in place and could rewrite a filename tag as visual. Re-analyze now prunes metadata that no longer matches the current path and keeps filename provenance when CLIP agrees.
- CLIP previously averaged frames before scoring. It now scores each sampled frame and keeps the top 5 labels above threshold. StashTag / Adult-content ViT pairing uses 5 evenly spaced frames. Multi-model review tagging sends 4 evenly spaced frames and normalizes percentage or word confidence values.
- Metadata matching normalizes hyphens and underscores in both filenames and vocabulary terms, and lets the longest phrase win. `non-explicit` now maps to General. Bare numbers such as `69` are ignored in filenames.
- Moving a file to another source folder created a new row and marked the old one missing. Deleting one duplicate and renaming the survivor also created a new row. Scan now relinks when exactly one unmatched on-disk file shares size and quick hash with one or more confirmed-missing rows, including across sources. Rows on offline or inaccessible sources are never relinked.
- Face Scan of already scanned videos still ran a full Auto Grouping pass. If no video needed a new scan, grouping is skipped and Job Status shows that, unless the previous face job was cancelled or failed. iOS activity chips now include relinked, analyzed, failed, analysis errors, and scan warnings.
- Regression coverage is in `backend/tests/test_v105_round2_audit_fixes.py`.

---

## 4. Next steps

1. **Leave installation to the user.** The `dist/` packages match the committed 1.0.5 source. The later grouping audit above requires a new build. Do not push or install unless asked.
2. **Update the installed PC app.** Quit GFramekeep, then either run `dist/GFramekeep-1.0.5-x64-setup.exe` or apply the patch:
   ```powershell
   $install = "$env:LOCALAPPDATA\Programs\GFramekeep"
   & "$install\runtime\python\python.exe" -c "import zipfile; zipfile.ZipFile(r'F:\FramekeeperG\dist\GFramekeep-1.0.5-patch.zip').extract('apply_patch.py', r'F:\FramekeeperG\dist')"
   & "$install\runtime\python\python.exe" F:\FramekeeperG\dist\apply_patch.py F:\FramekeeperG\dist\GFramekeep-1.0.5-patch.zip $install
   ```
   Confirm health reports `1.0.5`. Then retry AdaFace IR-101 and StashTag, and rerun Auto-group saved faces twice.
3. **Verify a fresh checkout.** Use [section 1 of the build guide](docs/BUILD.md) in a separate directory. Restore the seven ONNX files with `scripts/download_bundled_models.py --skip-fonts`. Run `--verify-only` and confirm six packs and eight files pass. Check that the runtime scripts restore FFmpeg, FFprobe and llama.cpp. Preserve the original runtime copies for reproducing 1.0.5.
4. **Exercise the desktop changes.** Use a test library in both profiles. Search for `part_1`, `100%`, an accented alias and an unidentified group. Interrupt the test worker, verify the cached-results warning or Retry button, then reconnect and confirm the query is preserved. Check rotated faces, sheet-only rescans, FC2 multipart grouping, and a second Auto-group pass on representative videos.
5. **Test the companion on macOS and devices.** Extract `dist/GFramekeepCompanion-1.0.5-Xcode.zip` and build in Xcode. Check biometric unlock, QR pairing, HLS seeking, Direct Play, sharing and compact and expanded layouts.
6. **Prepare the next release.** Build the frontend before the native executable so Tauri embeds the new UI. If `CARGO_TARGET_DIR` is set, copy the newly built `GFramekeep.exe` into `src-tauri\target\release\` before packaging. The packaging script replaces output files and removes older packages from `dist/`.

---

## 5. Watchouts

- **No auto-packaging:** Do **not** run staging, NSIS installer builds, patch ZIP creation, or Xcode ZIP packaging (`scripts/package_release.py`, `scripts/create_patch.py`, `makensis.exe`) after runs unless the user explicitly asks to package.
- **Hugging Face Xet hashes:** Pin `ModelFileSpec.sha256` to the LFS/file SHA-256 (`lfs.oid` in the Hub API). Do not copy `xetHash` or the CDN ETag. Those 64-character tokens identify the Xet object, not the downloaded ONNX bytes. AdaFace IR-101 and StashTag previously failed for this reason.
- **FC2 part filenames:** Keep `_FC2_RE` matching `FC2-PPV-1234567_7`. A trailing `\b` misses the part suffix because `_` is a word character, and the leftover `hhd800.com@` prefix is then parsed as studio code `hhd-800`.
- **Step B vs clustering floors:** Unnamed groups merged by filename or folder corroboration must stay together on the next auto-group. Step B visual purity floors are stricter than those corroboration floors.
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
  - If the environment sets `CARGO_TARGET_DIR`, `scripts\build_tauri.ps1` still reports `src-tauri\target\release\GFramekeep.exe`. Confirm that file's timestamp and FileVersion before packaging, and copy the sandbox-built exe there if Cargo wrote elsewhere.
- **Root files.** Use `HANDOFF.md` for project notes. Ask the user before removing any of the tracked media files.
- **Tagging defaults vs live config.** Source schema 3 migrates `multi-model-vision` tagging to CLIP on the next updated worker launch. Do not hand-edit `%LOCALAPPDATA%\GFramekeep\config.json`. The installed 1.0.4 app will keep writing the old tagger until it is replaced. After schema 3, a user can still choose the VLM pack for tagging.
- **Canonical tags vs synonyms.** Keep canonical vocabulary names registered before synonyms. `Explicit` must stay `Explicit`.
- **Rename relink.** Relink only when exactly one unmatched on-disk file shares size and quick hash with one or more `confirmed_missing` rows. If two surviving copies share that signature, leave them separate. Prefer the same source and the closest filename when several vanished duplicates remain.
- **Generic metadata tokens.** Do not restore short synonyms such as `pro`, `cam`, `mix`, `finish`, `toy`, `wet`, or `review`. They previously tagged ordinary filenames.
- **Face Scan grouping skip.** If `videos_scanned` is 0 and the last face job completed, leave regrouping to Auto-Group. Folder face scan still forces a rescan and then groups.
- **Vision Review token budget.** MiniCPM-V 4.5 can spend a short completion budget on reasoning and return empty `content`. Keep thinking disabled, `max_tokens` at 1024, and the reasoning-text fallback.
- **Framekeep-weights copies.** `F:\Offline AI LLM Models\Framekeep-weights` still contains six hash-named GGUF files similar in size to the VLM pack. Do not delete them unless the user asks.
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
