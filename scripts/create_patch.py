"""Build vHotpot-1.0.9-patch.zip containing the combined 0.15.1–1.0.9 backend modules,
desktop binary (when built), atomic patch applier, and SHA-256 compatibility manifest.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_patch_zip(out_path: Path) -> dict[str, object]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    backend_pkg = ROOT / "backend" / "vhotpot"
    py_files = sorted(backend_pkg.glob("*.py"))

    manifest_files = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fpath in py_files:
            rel = f"backend/vhotpot/{fpath.name}"
            zf.write(fpath, f"payload/{rel}")
            manifest_files.append({
                "rel_path": rel,
                "new_sha256": sha256_file(fpath),
                "size_bytes": fpath.stat().st_size,
                "allowed_base_sha256": [],  # Compatible with official 0.15.0 / 0.15.1 / 0.15.2 / 0.15.3 Python installs
            })

        manifest_path = ROOT / "models_bundled" / "bundled_manifest.json"
        if manifest_path.is_file():
            rel_bm = "models_bundled/bundled_manifest.json"
            zf.write(manifest_path, f"payload/{rel_bm}")
            manifest_files.append({
                "rel_path": rel_bm,
                "new_sha256": sha256_file(manifest_path),
                "size_bytes": manifest_path.stat().st_size,
                "allowed_base_sha256": [],
            })

        exe_path = ROOT / "src-tauri" / "target" / "release" / "vHotpot.exe"
        if exe_path.is_file():
            exe_sha = sha256_file(exe_path)
            exe_size = exe_path.stat().st_size
            for rel_exe in ("vHotpot.exe", "GFramekeep.exe"):
                zf.write(exe_path, f"payload/{rel_exe}")
                manifest_files.append({
                    "rel_path": rel_exe,
                    "new_sha256": exe_sha,
                    "size_bytes": exe_size,
                    "allowed_base_sha256": [],
                })

        manifest = {
            "patch_id": "vhotpot-1.0.9-cumulative",
            "target_version": "1.0.9",
            "includes": [
                "0.15.1 scalable actress grouping improvements",
                "0.15.2 remote-setting persistence across relaunch and forced kill",
                "0.15.3 sheet-aware full-resolution tile grouping and cache invalidation",
                "0.16.0 TLS-pinned HLS companion player, Super User AAD fallback & UI/UX reliability upgrades",
                "0.17.0 bundled llama.cpp GGUF runtime, face-scan resilience, iOS proxy/decode fix & Grid/Detail UI",
                "0.18.0 async sheet popup fix, sidecar sheet previews, iOS Videos/Actress Grid+Grouping parity, & anti-explosion SFace grouping",
                "0.19.0 GFramekeep rebrand, automatic Windows PC folder migration & custom iOS/Windows app icons",
                "0.20.0 Adult-content ViT URL fix, dual-model face AI (SFace + ArcFace/CLIP) with unified video+sheet fusion, & multi-size Video Grid UI",
                "0.21.0 Full GFramekeep iOS/iPadOS companion rebrand (project, bundle ID, Keychain, Bonjour, URL scheme, UI copy)",
                "0.22.0 iOS Videos & Actresses PC-parity multi-size grids & controls, HLS streaming pipeline fixes (HEAD/PTS/FIN/ATS/AudioSession), iPhone Duo & SDK 27.3 tuning, and auto/manual AI model update checking & application",
                "0.23.0 Precision-first actress face auto-grouping overhaul (SFace impostor-calibrated thresholds, removal of CLIP false boosts/merge shortcut, multi-pass constituent anti-chaining, stricter within-video track/sheet isolation, and automatic repair/splitting of impure unnamed multi-video groups)",
                "0.24.0 Automatic full separation, recheck & re-grouping of misgrouped unlocked videos across unnamed and named/favorited/reference actresses, within-video co-star decontamination, manual-merge video locking, and separation job telemetry",
                "0.25.0 Higher-recall precision-first actress auto-grouping: corroborated same-folder filename sequence & release multi-part clues, named actress/alias filename matching, centroid-cohesive mutual nearest-neighbor (MNN) recovery, adaptive denser video frame sampling, and filename-assisted job telemetry",
                "0.26.0 Folder-structure & structured filename-pattern assisted actress auto-grouping: relative nested performer folders below source roots, structured [Performer] / Studio - Performer / CamelCase / leading-index slot extraction, cross-folder performer-folder <-> filename matching, empirical bucket homogeneity gating against mixed dump folders & unknown studios, Step C preservation, and folder-assisted job telemetry",
                "0.27.0 Xcode 27 / iOS 27.3 companion compile fixes & strict concurrency safety, Activity/Job Status optimization with clear history & per-item dismiss (PC + iOS), PC minimize-to-tray server mode for iOS Companion, same-folder screenshot sheet & cover auto-detection (incl. landscape grids & single-video folder names + live Video Details sync), and AI cover generation from video content",
                "0.28.0 Large-catalogue speed & remote delta sync: SQLite v8 covering indexes + memory/mmap PRAGMAs + automatic changelog triggers, batched Videos/Actresses queries (no N+1), cached facets, GZip compression, ETag/304 conditional caching across API & assets, PC LRU ETag cache + prefetch + CSS content-visibility, and iOS persistent AES-256-GCM encrypted catalogue/image caches + incremental /api/sync/delta reconnects",
                "0.28.1 Stuck/orphaned background task fix: auto-reconcile stale running/queued job_history rows on startup/unlock and runtime reads, cancel/dismiss/clear stale DB rows cleanly, and gracefully mark active tasks cancelled on shutdown",
                "0.29.0 Full visual ensemble & graph pipeline: bundled SCRFD-10GF detector, ArcFace WebFace600K R50 (512-D Flip-TTA), Face Occluder FIQA, Age-Free Performer Role filter, optional downloadable AdaFace IR-101 WebFace12M, tilted/rotated face detection (±40°/±90°), temporal micro-burst tracklets, AS-Norm cohort calibration, constrained graph community detection, 2×2 multi-pose VLM montages, CUDA/DirectML/CPU ORT selector, and unified update check/update for all included & downloadable models",
                "0.29.1 Audit fixes, full 512-D pipeline wiring & speed optimization: fixed SCRFDDetector._centers (X,Y) anchor transpose bug (1800/1800 FP=0 on Olivetti 400), cached OpenCV FaceRecognizerSF/FaceDetectorYN & pack path lookups, batched Flip-TTA, deterministic 2D Umeyama SVD alignment, SCRFD close-up zoom-out fallback, SCRFD-aware _is_clean_saved_obs & occlusion gate, W600K/AdaFace wired across rival co-member/within-video/sheet-anchoring/audit/consolidation, IVF multi-probe 512-D retrieval above 8k exemplars, fused multi-backbone AS-Norm, smart sheet rotation skipping, female_prob serialization & iOS cache filter sync, and live model reload on settings/download completion",
                "0.29.2 RTX 5090 DirectML GPU packaging, CLIP vocab URL update fix, self-healing det0292 face scan signature, fast sheet stat-prefix cache check, OpenCV single-thread stability on Windows, thumbnail close-up retry skip, tagger prefer_gpu/cache invalidation sync, reference actress role backfill, and bundled_manifest patch inclusion",
                "0.29.3 Adult-movie auto-tagging (StashTag 28-class ONNX pack + Adult-content ViT Explicit/Suggestive/General + Standard CLIP vs Adult Movie selector + optional CLIP pairing), duplicate FastAPI /restore route fix, LlamaServerBackend model_dir forwarding & VLM JSON fence stripping, and friendly job status labels on PC & iOS",
                "0.30.0 iOS 27 Liquid Glass UI/UX redesign (Aurora Frost & Sapphire Light/Dark glass design system across PC desktop and iPhone/iPad companion, floating translucent glass sidebar/bars/modals, native iOS 26+/27 .glassEffect with .ultraThinMaterial fallback, appearance switcher, and frosted media HUDs)",
                "0.30.1 Actress Auto Grouping audit fixes: aligned 512-D rival co-member/anti-chaining/folder-clue logic, legacy contact-sheet sliding-window exclusion fix, single-view 512-D retrieval, offline frame observation preservation + thumb/still signature invalidation, partial 512-D retention & per-backbone scale-adaptive AS-Norm, Step B pure-group churn guard, calibrated sharpness/SCRFD/occlusion gates + padded occluder ROI + micro-burst weighting + locked-uncredited fix, partial-backfill FIQA occlusion preservation, manual-move/PATCH observation sync, ensemble-toggle/cancel/VLM-cap-cache wiring",
                "0.30.2 Folder Scan & Face Scanning audit fixes: cancel-safe face scan/auto-group, per-video error isolation, overlapping source rejection + cross-source skip, :offline face scan marker for reconnect rescan, sibling sidecar prefix collision guard + deleted sheet cleanup, changed-file generated-sheet & AI-tag invalidation, full rescan duplicate indexing & AI re-analysis, O(N) DirSidecarIndex, single-handle thumbnail batch decode + FFmpeg fallback, unlocked thumbnail & face-crop disk pruning, empty-frame SCRFD fast exit (15->5 calls), DB-lock-free scan/thumb/sheet/crop I/O, sheet-only face scan fast path & vision-toggle decoupling, single-flight exclusive job groups, and PC/iOS UI reconnect/rescan/summary upgrades",
                "0.30.3 iOS<->PC Connection, Security & AV1/HEVC/Direct-Play Streaming upgrade: 730-day HT210176-compliant TLS cert auto-renewal preserving SPKI pin + gframekeep.local SAN, HTTP compat listener restricted strictly to GET/HEAD /api/stream/*, VPN/virtual adapter deprioritization (physical LAN first) + multi-IP Bonjour TXT discovery + Windows Firewall check/allow helper, /api/profiles/status 401 fix, port bounds validation (1..65534), MPEG-TS monotonic PTS fix, HLS v7 fMP4 continuous-window AV1 (RTX NVENC) & HEVC (hvc1) streaming with byte-identical init.mp4 reuse and exact sidx/tfdt timestamp shifting, zero-transcode Direct Play for native MP4/M4V/MOV, VTIsHardwareDecodeSupported codec negotiation on iOS, streaming zero-buffer LocalPinnedHLSProxy with upstream cancellation, full-speed URLSessionDownloadTask Share (for_share=true skips prewarm), position-preserving quality/codec switches without dual-load race, sliding long-video stream token TTL, and profile-isolated Super User HLS cache wiped on lock/logout/shutdown",
                "0.30.4 Video Details audit fixes (PC + iOS): slash-tag delete/reject/restore support (fetish/BDSM via query & {tag:path} routes), offline-drive 409 guards preventing blank sheet overwrite / wiped AI tags / explored timestamp corruption, custom frame timestamp validation (0..duration) & DB-lock-free still/AI-cover generation, orphaned still/cover JPEG cleanup, explicit Scan folder media (prefer_folder_media=True) with cache-path existence checks, is_missing=1 returning 404 & read-only sidecar discovery outside db.tx(), SCRFD vs YuNet AI cover model attribution, PC/iOS sheet & cover cache-busting + eviction, native Tauri sheet window reload on regeneration, Escape capture inside still lightbox, unbounded searchable Primary Actress picker (PC + iOS), UI error handling & navStack pop on delete, iOS FitLayoutScrollView auto-fit zoom fix, and iOS Video Details parity (rename title, unlock auto thumb, always-visible candidates, Use Frame alert, full tech specs/models used, permanent delete confirmation)",
                "1.0.0 Milestone Release — AI Settings audit fixes, UX redesign & full documentation: throttled SSE download updates & fixed PC infinite hydrate() flood, strict PUT /api/ai/settings validation (tagger/model_folder/reset_model_folder), offline-safe detect_hardware() with 30s GPU cache, unified llama-server readiness check across Settings/Preview/analyze_video/execution, LlamaServerBackend dynamic prefer_gpu (-ngl 99 vs 0) & unload on setting change, strict source-folder scope validation & scoped previously_analyzed_count, verified file reuse when expanding Multi-model (qwen_only -> selective), cancel preserves Ready state & emits SSE on pause/cancel, DELETE /api/ai/models/{pack_id} uninstall/revert, POST /api/ai/model-folder/open, deprecated legacy arcface-r100 marker, live iOS download polling/speed/error/retry/scope parity, and streamlined PC + iOS AI Settings UI with clear Multi-Model Vision Review & pipeline explanations",
                "1.0.1 User Switching, iOS Connect/Login & Apple Design Language Release: authenticate-first /api/profiles/switch with sliding-window auth rate limiting (429), single active session per companion device, centralized Super User lock/logout/revoke/remote-disable DB + HLS cache + active-job cleanup, Bonjour TXT port advertisement, pair/complete configured_username pre-fill, PC state hygiene (facets/modals/error handling/Ctrl+Shift+L) & enhanced ProfileSwitchModal (eye toggle, Caps Lock, backdrop/Esc), iOS stacked-sheet Super User Menu bug fix, persistent Keychain live session token resume, opt-in Face ID/Touch ID quick sign-in & Super User quick-unlock, QR camera authorization + reticle + torch, 1-tap Paste, live PC reachability + Edit Address sheet + Bonjour auto-heal, unpair confirmation dialogs, deduplicated login errors, sync generation guard, and Apple HIG calm neutral-luminous Liquid Glass redesign across PC and iOS",
                "1.0.2 Whole-App Integration, Security & Concurrency Audit Release: per-launch CSPRNG FRAMEKEEP_IPC_SECRET enforcement across Tauri/PC/SSE/assets, strict CORS origin allowlist & CSP, /api/assets cache-dir confinement blocking DB/vault files, Win32 ChildJobObject + exponential-backoff supervisor + 4.5s graceful shutdown + video-extension allowlist in Tauri, SSE Subscriber sentinel teardown on lock/switch/logout/revoke/shutdown, SQLite v10 asset-pruning indexes + trg_sync_actresses_upd video changelog propagation + thread-local WAL reader pool, DatabaseManager.get() key guard above cache, LlamaServerBackend stderr drain thread + idle unload + lock-guarded unload, ORT _infer_lock thread safety, atomic models_registry writes, guarded female_prob updates, scanner visual-tag cleanup & hoisted SELECT, reconnect_source sidecar/still/sheet rewrite, HLS generation guard + orphan-safe pruning, PC NavSnapshot Video->Actress->Back round-trip + debounced search + smart facets + Actress online-lookup modal fix, and iOS Xcode 26/27 & Swift 6 fixes (AnyShapeStyle, Sendable DTOs, TopWindowOverlayController above all modals, nested ObservableObject forwarding, QRCoordinator serial queue, LAError fix, forestGreen removal, nested NavigationLink fix, Dark LaunchBackground)",
                "1.0.3 Round-2 Adversarial Audit Release: persisted user-private runtime_ipc.json secret for relaunch reuse & NSIS upgrade shutdown, bounded SQLite WAL reader pool with shutdown synchronization, CORS expose_headers for ETag/Content-Disposition HTTP 304 caching, /api/sync/delta snapshot_start_rev + client reset_required handling, path-traversal confinement on cover_asset_rel & online_lookup crop_rel, drive-root subfolder deletion & reconnect_source overlap/IntegrityError guards, empty-selection vision AI guard, DirectML _infer_lock coverage, SHA-256 HLS segment dir & Popen cancellation, idle VLM reaper thread, stream token pc-local & PermissionError 401 handling, PC search/facet/detail/AI/Companion/Duplicates race & error-handling fixes, iOS LocalPinnedHLSProxy serial finalization, wrong Super User password separation, single TopWindowOverlayController with scene/theme/biometric guards, NSPhotoLibraryAddUsageDescription, Keychain NSLock, nested syncStore forwarding, AVPlayer lock pause, bannerError HUD, mutable sheet_previews cache eviction, and Bonjour cert-match hardening",
                "1.0.4 Face Scanning & Actress Auto-Grouping Audit Release: SQLite v11 multi-video actress_exclusions & pruning indexes, ORT DirectML/CPU SFace (41.6x faster) & CPU-only genderage, ORT_ENABLE_ALL on FP32 CNN face models (keeping ORT_ENABLE_BASIC on quantized ViTs), oval 1.56x Face Occluder + batched inference, rotated face detection (±40°/±90°/180°) & ROI counter-rotation refinement, CLIP scene AI cover generation, stale sheet_meta_json clearing, pre-geometry rotated portrait sheet decode, thumbnail INSTR('_b') primary-election fix & scoped bulk recompute, offline online_sig preservation, named/fav/locked centroid-matched rescans, full sheet_only anchor/exclusion/cleanup path, sequential cap.grab() bursts & ffmpeg fallback, 16-exemplar self-owner masking + contiguous BLAS-3 GEMM IVF, connected-component studio-folder rejection, _STUDIO_CODE_RE date stripping (>=3 digits), vectorized Step B outlier-only splitting, Step C non-cloning manual_separation, safe _consolidate_per_video_saved_evidence, diverse medoid AS-Norm cohort + ada_sf priority + hub exemptions, breadth-first multi-model VLM batch review + Stage-3 veto & _parse_face_verdict, and persistent llama-server HTTP client",
                "1.0.5 Catalogue search, model checksum, and grouping stability release: Unicode/_/% search matching with Retry and cached-result labels, AdaFace IR-101 and StashTag SHA-256 pins corrected from Hugging Face Xet hashes, update checks treating 64-character ETags as revision IDs, FC2 multipart IDs kept when a part suffix follows the catalog number, unnamed folder/filename-corroborated groups preserved across a second auto-group, videos_reassigned counted from actual primary-actress changes, empty llama-server vision replies reported clearly, renamed/moved videos relinked during folder scans, CLIP default tagging with stale-tag cleanup, and AI Settings feature guidance",
                "1.0.6 Actress Auto Grouping keeps co-stars separate, preserves manual corrections during rescans, and avoids reprocessing unchanged face data. Large groups use less memory.",
                "1.0.7 Face Scan snaps Video Details face thumbnails from the scanned frame timestamps. PC and iOS resume playback from the saved position after an app restart.",
                "1.0.8 Face review queue, pinned face anchors, Videos tab catalogue controls, AI Settings tabs, PC HLS playback fallback, and Continue Watching resume.",
                "1.0.9 Face Scan recovery, Auto Grouping calibration and accuracy updates, redesigned Videos controls, vHotpot display name, and vHotpot internal IDs.",
            ],
            "compatible_base_versions": ["0.15.0", "0.15.1", "0.15.2", "0.15.3", "0.16.0", "0.17.0", "0.18.0", "0.19.0", "0.20.0", "0.21.0", "0.22.0", "0.23.0", "0.24.0", "0.25.0", "0.26.0", "0.27.0", "0.28.0", "0.28.1", "0.29.0", "0.29.1", "0.29.2", "0.29.3", "0.30.0", "0.30.1", "0.30.2", "0.30.3", "0.30.4", "1.0.0", "1.0.1", "1.0.2", "1.0.3", "1.0.4", "1.0.5", "1.0.6", "1.0.7", "1.0.8"],
            "required_markers": ["backend/vhotpot/__init__.py"],
            "legacy_required_markers": ["backend/framekeep/__init__.py"],
            "unsupported_modules": ["legacy_v012_monolith.dll", "unsupported_custom_worker.pyd"],
            "files": manifest_files,
        }
        zf.writestr("patch_manifest.json", json.dumps(manifest, indent=2))
        zf.write(ROOT / "scripts" / "apply_patch.py", "apply_patch.py")

    return {
        "patch_zip": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "file_count": len(manifest_files),
    }


if __name__ == "__main__":
    info = build_patch_zip(ROOT / "dist" / "vHotpot-1.0.9-patch.zip")
    print(json.dumps(info, indent=2))
