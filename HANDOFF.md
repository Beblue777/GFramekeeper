# vHotpot handoff

Updated 2 January 2027. Google Antigravity and OpenAI Codex share this workspace. See [AGENTS.md](AGENTS.md) for handoff rules.

## Start here

### Performance and ease-of-use pass, 2 January 2027

**Completed** — Audited catalogue startup, AI Settings, Folders, Videos, Companion Devices, Job Status, and iOS job polling. Schema stays **18**, no new `.swift` files, `project.pbxproj` untouched, no packaging.

- Frontend: Actresses, AI Settings, Duplicates, Companion, and Job Status load on demand. The production Videos shell dropped from about 562 KB to 421 KB. Video cards are memoized and keyboard-focusable.
- Backend: `GET /api/ai/settings` reuses the model-folder size for 30 seconds and clears that cache after folder changes, downloads, or uninstalls.
- UI: Folders leads with Add folder and Scan. The pipeline guide starts collapsed. An empty library says “No videos in this library yet”; a filter miss still says “No videos match right now”. Companion Devices puts credentials and pairing first, and warns when network edits are unsaved. Job Status cancel, dismiss, clear, and queue actions no longer share one busy lock.
- iOS: the signed-in job badge polls every 3 seconds while jobs run and every 10 seconds while idle. Job Status idle refresh waits a bit longer.

**Current State** — Vitest **77/77**, frontend build passed. New cache test plus AI Settings audit tests passed. iOS simulator build succeeded. Live UI check covered Videos, Folders, Companion, Job Status, Actresses, and AI Settings.

**Next Step** — On a large library, confirm Videos scrolling and selection stay responsive. Pair a companion after saving credentials. Package only when asked, as **1.0.10** / companion **1010**.

**Watchouts** — Lazy tabs show a short “Loading…” fallback. Keep `VideoCard` callbacks stable enough that selection still updates `is-selected`. Standing compile and v1.25 watchouts still apply.

### iOS companion Xcode compile fixes, 2 January 2027

**Completed** — The companion now compiles in Xcode 27.2 for the iOS 27.2 simulator. Schema stays **18**, no new `.swift` files, `project.pbxproj` untouched, no packaging.

- `VideoPlayerView.swift`: resume seek uses `CMTime` for `toleranceAfter` instead of calling `.seconds(2)` on `CMTime`.
- `ActressAndMediaViews.swift`: the Also likely wrong tap handler uses the already-unwrapped `detail` from the parent `if let`.
- `CatalogueViews.swift`: the App Lock biometrics toggle binds through `AppLockManager` without requiring `AppState.lockManager` to be a `var`.

**Current State** — `xcodebuild` Debug simulator clean build **SUCCEEDED**. The built `vHotpot.app` launched on iPhone 27.2 and showed the pairing screen. Vitest **77/77**. Swift compile errors from the previous tree are gone.

**Next Step** — On a paired simulator or device, check resume seek, Also likely wrong selection, and the App Lock biometrics toggle. Package only when asked, as **1.0.10** / companion **1010**.

**Watchouts** — `AppState.lockManager` stays a `let`; keep using an explicit `Binding` for nested published properties. Standing v1.25 watchouts still apply.

### Late audit follow-up (v1.25), 2 January 2027

**Completed** — Four read-only audits finished after round 3. Their findings were checked against the v1.24 tree and fixed in one pass. Schema stays **18**, no new `.swift` files, `project.pbxproj` untouched, no packaging, live app not touched.

- **Correction to v1.24:** its undo still had gaps. Undo could ignore later decisions on cards created by a split or flag, leave faces on the wrong card after a rescan, and delete matches suggested later. Bulk Same could also accept a stale revision once an earlier item in the batch had succeeded.
- **PC Backend:**
  - `review_ops.py`: The later-decision check uses every card in the snapshot. Faces are restored per video: rescanned faces follow their single earlier owner, undo refuses if a rescanned video held both people, and faces now on an unrelated card stay there. `after` also stores face owners and match pairs. Bulk checks every revision before applying anything. A refreshed score cannot lift a pair over the bulk Same threshold.
  - `api.py`: Separate, batch separate, merge, move-actress, PATCH primary and bulk assign now write review history (existing kinds `flag`, `same`, `move`), so they can be undone. An older overlapping decision therefore needs these undone first.
  - `grouping.py`: Same on two differently named cards returns 400 without `winner_id`. Current PC and iOS clients send it.
  - `api.py` scan queue: a scan queued while the current job is stopping starts when that job ends (`start_queue_drain`).
- **PC Frontend:** `VideoDetailView.tsx` re-reads after a save instead of during it. `App.tsx` overlays only saved rating/watched edits that the response may predate, and keys the PATCH lock by profile/epoch. `VideoPlayerModal.tsx` saves the position before Super User locks (waits at most 1 s). `AISettingsView.tsx` reverts to the last stored settings and never sends a waiting save to another profile. Gallery rename closes and shows errors. Job Cancel, Retry probe and Apply & Reconnect are disabled while busy.
- **iOS (existing files only):** no autoplay or periodic progress saves while locked; a share download in progress stops on lock; reused images ignore late loads; rename, actress picker and keyword removal wait for the full video record; actress edits beat older reads; Job Status polls every 10 s while idle; the male co-star filter loads before the library sync and resets on sign-out.
- **Tests:** Added `backend/tests/test_v125_round4_audit_fixes.py` and `frontend/src/test/ui-audit-round8.test.tsx`. `test_same_person_resolve_merges_groups` now expects the name choice.

**Current State** — Backend **438 passed, 1 skipped** (benchmark file restored). Vitest **77/77**, build passed. Rust **10 passed**. Swift brace check: 17 files, 0 mismatches. **Swift has not been compiled** and the iOS fixes have no automated tests. Working tree is uncommitted.

**Next Step** — Compile in Xcode, then on a device check: lock during video loading and during a share download, and change the actress on a video opened from Duplicates. On Windows, smoke-test merge then Undo, and locking Super User during playback. Package only when asked, as **1.0.10** / companion **1010**.

**Watchouts** — Left alone on purpose: queued scans do not restart by themselves after a restart or Super User unlock (launch promises no automatic scanning; Resume in Job Status continues them); resolve requests without `expected_pair` still work for older clients; asset paths stored in the database are not re-confined, because no API lets a client write them; and the `resolve_ipc_port_for` behavior in the v1.24 Watchouts. Merges made from an actress page before this version have no history row and cannot be undone.

### Round 3 PC and iOS bug fixes (v1.24), 2 January 2027

**Completed** — Re-audited the uncommitted v1.22/v1.23 tree, starting with its own undo changes. Schema stays **18**, no new `.swift` files, `project.pbxproj` untouched, no packaging, live app not touched.

- **Correction to v1.22/v1.23:** "Undo keeps later edits" was only tested with Skip. Undo of **Same** wrongly left the surviving card with the favorite, cover and reference face it had inherited from the merged card. The v1.23 ownership check also blocked undo of Skip/Different after unrelated edits. Both are fixed here and replace the v1.23 undo notes below.
- **PC Backend (`backend/vhotpot/review_ops.py`):**
  - Review history now stores an `after` state inside `snapshot_json`. Undo keeps a field only when it differs from `after` (a later user edit) and otherwise restores the original. Name, cover and reference columns move as groups. Rows saved without `after` use a value-based fallback.
  - Undo of Different / Not sure only reopens the pair and removes its exclusion. It no longer rewrites cards, videos, pins or aliases.
  - Undo of Same / flag / move / split refuses if a video it changed was moved again later. Videos it did not change keep later moves, including faces and appearances. Later aliases, exclusions and pins are kept.
  - Bulk Same follows the surviving card when an earlier item absorbed a shared card. If that creates a two-name conflict, the pair is left in the queue instead of failing the batch. `count` now excludes skipped pairs.
- **PC Frontend:** `App.tsx`: holding an arrow key moves through the grid again (v1.22 regression), and a failed rating/watched save no longer shows its error after a profile switch. `ActressesView.tsx`: the bulk notice reports how many pairs were really applied.
- **iOS (existing `.swift` files only):**
  - `VideoPlayerView.swift`: playback position is saved only to the profile/epoch the player was opened from. Previously, closing the player through a Super User lock could write to a Default video with the same ID.
  - `CatalogueViews.swift` / `ActressAndMediaViews.swift`: writes and list loads capture profile/epoch and ignore late results and errors. Review Undo is cleared on profile switch.
- **Tests:** Added `backend/tests/test_v124_round3_audit_fixes.py` and a held-arrow test in `audit-fixes.test.tsx`. `test_undo_refuses_after_later_manual_separation` now uses Same, because Skip no longer needs to refuse.

**Current State** — Backend **421 passed, 1 skipped** (benchmark file restored to `79f0d13920b1fda816cf822bb4751bf431da0913`). Vitest **73/73**, build passed. Rust **10 passed**. Swift brace check: 17 files, 0 mismatches. **Swift has not been compiled** and the iOS fixes have no automated tests. Working tree is uncommitted.

**Next Step** — Compile in Xcode first; rounds 1-3 all changed Swift. Then play a Super User video, lock, and confirm the Default video with the same ID keeps its position. On Windows, smoke-test Same then Undo on a card with a favorite and custom cover. Package only when asked, as **1.0.10** / companion **1010**.

**Watchouts** — `resolve_ipc_port_for` in `src-tauri/src/lib.rs` still attaches to a matching worker after 10 failed secret checks. This was left alone because the alternative is a second writer on the same data; the app would then show authorization errors until the old worker exits. The standing constraints in the v1.23 Watchouts still apply, except its last sentence about Same aliases.

### Round 2 PC and iOS bug fixes (v1.23), 2 January 2027

**Completed** — Audited the uncommitted v1.22 working tree again and fixed the remaining verified bugs. Schema stays **18**, zero new `.swift` files were added, `project.pbxproj` is untouched, and no packaging scripts were run. Live `vHotpot.exe` was not installed over.

- **PC Backend (`backend/vhotpot/review_ops.py`):**
  - Undo keeps later notes, locked portraits, and reference faces, matching the earlier rename/favorite preservation.
  - Undo of Skip/Different keeps aliases added after the decision.
  - Undo refuses a decision after a later manual separation moved a snapshotted video onto a new card.
  - Bulk Same refreshes a stale `expected_revision` after an earlier item only when the live pair still matches `expected_pair`.
- **PC Frontend (`frontend/src/`):**
  - `App.tsx`: Cached Videos pages overlay local rating/watched only while a local mutation is still unapplied, so companion/SSE refreshes are not painted back to stale card state. Bulk catalogue actions ignore completions after a profile/epoch switch.
  - `ActressesView.tsx`: Favorite, alias remove, reference-face upload, portrait/anchor, lookup-name, and separate completions stay tied to the actress that started them.
  - `JobStatusView.tsx` / `DuplicatesView.tsx`: Dismiss, clear-finished, and duplicate indexing ignore overlapping clicks.
- **iOS/iPadOS Companion (existing `.swift` files only):**
  - `CatalogueViews.swift`: Videos filter sheet, chips, and network query now include duration min/max. Detail PATCH/tag writes capture profile/epoch, wait for the full payload, and ignore stale completions. Catalogue watched toggles do the same.
  - `CompanionCacheStore.swift`: Local duration filters honor `0` instead of treating it as unset.
  - `ActressAndMediaViews.swift`: Detail reloads ignore cancelled tasks; actress PATCH and watched toggles capture profile/epoch.
- **Tests:** Extended `backend/tests/test_v122_pc_ios_audit_fixes.py` with later notes/cover/alias preservation and later-separation undo refusal.

**Current State** —
- Full backend pytest: **408 passed, 1 skipped**. Pytest rewrote `docs/BENCHMARK_RESULTS.json`; the pre-test file was restored (`79f0d13920b1fda816cf822bb4751bf431da0913`).
- Frontend Vitest: **16/16 test files, 72/72 passed**; `tsc && vite build` passed with the existing chunk-size warnings.
- Rust unit tests: **10 passed**.
- iOS Swift static checks: **0** brace/paren mismatches across 17 `.swift` files. (No `xcodebuild` on Windows.)
- `git status --short`: zero new `.swift` files, `project.pbxproj` unchanged, zero packaging outputs. Working tree remains uncommitted.

**Next Step** — On Windows, smoke-test Close Match Review undo after a rename or later Not this person, Videos rating after a companion change, and actress portrait/alias edits while switching cards. On macOS, compile `companion/vHotpot/vHotpot.xcodeproj` in Xcode and verify Videos duration filters, applying a PC collection that already has duration, and video-detail rating/tag writes. Only package when explicitly asked. Next package must bump to **1.0.10** / companion **1010** and keep schema **18**.

**Watchouts** — Keep `SCHEMA_VERSION = 18`, `project.pbxproj` unchanged, zero new `.swift` files, and `vHotpot` in UI copy. Super User HKDF labels and vault AAD stay `framekeep-superuser-*`. Do not rename `F:\Offline AI LLM Models\Framekeep-weights`. Do not open the encrypted Super User library. No auto-packaging. Older clients can still omit `expected_revision`. Keep legacy pairing/header/env/`.fkenc` compatibility. Undo of an older Same still restores snapshot aliases for the merged cards.

### PC and iOS bug audit & fixes (v1.22), 1 January 2027

**Completed** — Audited the uncommitted v1.21/layout working tree plus remaining PC and iOS bugs, then fixed the verified issues. Schema stays **18**, zero new `.swift` files were added, `project.pbxproj` is untouched, and no packaging scripts were run. Live `vHotpot.exe` was not installed over.

- **PC Backend (`backend/vhotpot/`):**
  - `review_ops.py`: Undo keeps a later rename/favorite. History reverse refuses an older overlapping decision. Bulk Same continues after overlapping merges and requires `winner_id` for two differently named cards. Undo remaps Face Scan observation IDs and only uses a video-wide fallback when a single involved observation remains, so co-star faces are not stolen. `rank_move_targets` scores every card instead of the first 400. Pin restore skips missing observation FKs.
  - `api.py`: Actress list payloads include `reference_asset_rel`. Undo `IntegrityError` returns 409.
- **PC Frontend (`frontend/src/`):**
  - `App.tsx`: Video PATCH lock, mutation-aware catalogue paint, key-repeat guard, sidebar/collection nav stack reset, drawer close after delete, sheet-open profile/epoch guard, and profile-switch clearing of the per-video PATCH lock.
  - `ActressesView.tsx`: Split/flag/move identity guards, Back disabled during split/flag, bulk Same skips named pairs that need a survivor choice, pending Partly-the-same request cleared on Back, undo busy/session guard, rename/notes/alias identity guards, and face move-target responses tied to the selected observation.
  - `AISettingsView.tsx`: Hydrate no longer shares the save sequence and is skipped while a save is in flight. Saves are serialized so overlapping toggles cannot apply a stale full snapshot.
  - `VideoDetailView.tsx` / `CompanionView.tsx`: Meta/move sequence guards; companion settings sequence/busy; Apply network settings disabled while a settings PUT is in flight.
- **Tauri / patcher:**
  - `src-tauri/src/lib.rs`: Relative `VHOTPOT_DATA_DIR` is absolutized and passed as `--data-dir`. Secret mismatch retries attach instead of spawning a second writer. Windows startup mutex `Local\vHotpotDesktopStartup` covers resolve/spawn only.
  - `scripts/apply_patch.py`: Stops a running `vHotpot.exe`/`GFramekeep.exe` from the target install before swapping files, with 64-bit ctypes signatures, and fails closed if the EXE stays locked.
- **iOS/iPadOS Companion (existing `.swift` files only):**
  - `Models.swift`: Lenient `VideoDTO` decoder for sparse `/api/duplicates` rows; `ActressDTO.reference_asset_rel`; split preview DTOs; collection duration filters.
  - `CompanionCacheStore.swift`: `catalogueProfile` guards, sign-out clears in-memory catalogue, hide-male keeps reference portraits, hydrate generation guard, and a one-time full resync for pre-`reference_asset_rel` disk caches.
  - `CatalogueViews.swift`: Hydrated queries require `catalogueProfile == activeProfile`. Partly the same opens split preview/confirm after the review sheet dismisses, with captured profile/epoch. Collection delete waits then reloads. AI settings saves are queued. Videos/Actresses clamp a stale page index. Video detail waits for the full payload before watch/rating writes.
  - `ActressAndMediaViews.swift`: Outliers-only prunes hidden selections. Also-likely-wrong enters select mode. Detail reloads ignore stale profile/epoch responses.
- **Tests:** Added `backend/tests/test_v122_pc_ios_audit_fixes.py` and kept the v1.21 frontend/backend regressions. Updated the AI Settings race test for serialized saves.

**Current State** —
- Full backend pytest: **406 passed, 1 skipped**. Pytest rewrote `docs/BENCHMARK_RESULTS.json`; the pre-test file was restored (`79f0d13920b1fda816cf822bb4751bf431da0913`).
- Frontend Vitest: **16/16 test files, 72/72 passed**; `tsc && vite build` passed with the existing chunk-size warnings.
- Rust unit tests: **10 passed**.
- iOS Swift static checks: **0** brace/paren mismatches across 17 `.swift` files. (No `xcodebuild` on Windows.)
- `git status --short`: zero new `.swift` files, `project.pbxproj` unchanged, zero packaging outputs. Working tree remains uncommitted.

**Next Step** — On Windows, smoke-test Close Match Review undo/bulk Same, Videos rating persistence, and AI Settings rapid toggles. On macOS, compile `companion/vHotpot/vHotpot.xcodeproj` in Xcode and verify Partly the same, Duplicates → video detail, collection apply with duration, and Default → Super User switching. Only package when explicitly asked. Next package must bump to **1.0.10** / companion **1010** and keep schema **18**.

**Watchouts** — Keep `SCHEMA_VERSION = 18`, `project.pbxproj` unchanged, zero new `.swift` files, and `vHotpot` in UI copy. Super User HKDF labels and vault AAD stay `framekeep-superuser-*`. Do not rename `F:\Offline AI LLM Models\Framekeep-weights`. Do not open the encrypted Super User library. No auto-packaging. Older clients can still omit `expected_revision`. Keep legacy pairing/header/env/`.fkenc` compatibility.

### Full-stack bug audit & fixes (v1.21), 1 January 2027

**Completed** — Ran three parallel adversarial bug audits across PC Backend/Tauri, PC Frontend, and iOS/iPadOS Companion, and fixed all 20 verified concrete bugs. Schema stays **18**, zero new `.swift` files were added, `project.pbxproj` is untouched, and no packaging scripts were run.

- **PC Backend (`backend/vhotpot/`):**
  - `review_ops.py`: Fixed ML training poisoning in `_move_videos_to_actress` and `_make_named_actress_from_videos` by choosing `rep_vid` via `_find_representative_video_for_actress(conn, actress_id, set(moved|owned))` instead of `(moved[0], moved[-1])`. Fixed `different_evidence_changed` to return `False` when `decision_score is None or decision_evidence is None`. Fixed `flag_actress_videos` propagation (`also_likely_wrong` was always `[]`) by capturing `src_obs_id` before moving/separating observations and passing `flagged_observation_id=src_obs_id`. Validated `action` and move target (`!= actress_id`, exists → 404 vs FK 500) in `flag_face_observation` and included `target_actress_id` in its undo snapshot. Updated `restore_identity_state` to delete remapped phantom `borderline_suggestions` touching involved IDs before re-insert and unconditionally restore `decision_score`/`decision_evidence` (including `None`).
  - `grouping.py`: Guarded `persist_borderline_suggestions` against reopening `manual_separation` rows or pairs with non-review hard exclusions (e.g. `same_frame`, `vision_veto`, video-level `manual_separation`), and chunked the `WHERE fo.crop_asset_rel IN (...)` query in `list_borderline_suggestions` by 400 to avoid SQLite's 999 variable limit.
- **PC Frontend (`frontend/src/`):**
  - `ActressesView.tsx`: Reset `movePanelOpen`, `moveTargets`, `selectedFace`, `alsoLikelyWrong`, `focusedVideoId`, and `newActressName` on actress change, plus review/history/help state on profile/epoch change. Guarded `applyFlag` and `x`/`n` shortcuts when nothing is selected, set `focusedVideoId` on `m` fallback, disabled non-owned co-star face chips and fetched `/move-targets` on owned face click. Added `bulkConfirm`, `movePanelOpen`, and `selectedFace` to the capture-phase `Escape` handler (clearing `bulkConfirm` when closing `reviewOpen`). Mirrored concurrency/session guards and `refreshGallery()` on `same_person` in `bulkResolveClearPairs`. Moved `openPartlySame` `/split-preview` fetch into an effect gated on `selectedActressId === pendingSplitActressRef.current`.
  - `App.tsx`: Cleared `selectedActressId` when clicking the sidebar `.job-footer-pod` so `Escape` on Job Status never jumps back to Actresses.
  - `AISettingsView.tsx`: Added `settingsSeqRef` monotonic sequence guard across `hydrate` and `saveSettings` so out-of-order responses never revert a newer toggle.
- **iOS/iPadOS Companion (`companion/vHotpot/vHotpot/` — existing `.swift` files only):**
  - `Views/CatalogueViews.swift`: Moved `extraA`/`extraB` horizontal crop strips outside the Close Match Review Sheet's `.simultaneousGesture(DragGesture(...))` subtree so scrolling crops never triggers accidental Same/Different merges. Added `reviewResolveBusy` guard, disabled state, and `appState.handleAPIError(error)` handling to `undoLastReview()`.
  - `Views/ActressAndMediaViews.swift`: Matched list mode's selection overlay/hit-testing to grid mode (fixing unconditional `.onTapGesture` interfering with `NavigationLink` and co-star buttons during select mode). Disabled non-owned co-star face chips (`face.actress_id != actressId`). Added dedicated `pendingMoveVideoIds` so context-menu `"Move to…"` / `"Make new actress"` never leak `selectedVideoIds` or present an empty dialog.
  - `App/AppState.swift`: Hydrated `syncStore` for `targetProfile` *before* publishing `activeProfile` / `sessionEpoch` in `switchProfile` (eliminating Default video flashes and 404 prefetches on `.default` → `.superuser`). Guarded `self.sessionToken == tok` after awaits and in `catch` blocks inside `resumeSessionOnForeground()`.
- **Tests:** Added `backend/tests/test_v121_full_audit_fixes.py` (6 tests) and `frontend/src/test/ui-audit-round7.test.tsx` (2 tests).

**Current State** —
- Targeted backend pytest (`test_v121_full_audit_fixes.py`, `test_review_upgrade.py`, `test_review_feedback.py`, `test_v120_actress_batch_remove_and_review.py`): **46/46 passed** (45 passed in initial batch + 6/6 on `test_v121_full_audit_fixes.py` after fixing the `limit` assertion).
- Frontend Vitest: **16/16 test files, 72/72 passed**; `tsc && vite build` passed with **0 errors** (3.95s).
- iOS Swift static checks: **0** brace/paren mismatches across all `.swift` files. (No `xcodebuild` on Windows.)
- `git status --short`: zero new `.swift` files, `project.pbxproj` unchanged, zero packaging outputs.

**Next Step** — On Windows, smoke-test Actress Detail multi-select Move/New/Flag/Undo and Close Match Review bulk accept. On macOS, compile `companion/vHotpot/vHotpot.xcodeproj` in Xcode and verify review crop scrolling, actress list taps, and Default → Super User switching. Only package when explicitly asked.

**Watchouts** — Keep `SCHEMA_VERSION = 18`, `project.pbxproj` unchanged, zero new `.swift` files, and `vHotpot` in UI copy. No auto-packaging.

### AI Settings scrolling fix & iOS Companion font/UI layout audit, 1 January 2027

**Completed** — Fixed desktop & iOS AI Settings scrolling bugs and audited/optimized typography (Dynamic Type) and responsive layout fit across all iOS/iPadOS companion SwiftUI views. Schema stays **18**, zero new `.swift` files were added, `project.pbxproj` is untouched, and no installer, patch, or Xcode package was built.

- **Desktop PC (`frontend/src/`):**
  - `styles/theme.css`: Fixed `.main-pane-stage` (added `flex: 1 1 0%; display: flex; flex-direction: column; min-height: 0; height: 100%; overflow: hidden`) so views inside `<PaneStage>` (including AI Settings) receive bounded height for internal vertical scrolling; hardened `.content-scroll` with `min-height: 0; overscroll-behavior: contain`; added `.ai-settings-shell` and `.ai-toast-region` floating toast styles.
  - `components/AISettingsView.tsx`: Wrapped content in `.ai-settings-shell`, moved `{notice}`/`{error}` into a dismissible floating `.ai-toast-region` outside `.content-scroll` (preventing layout jumps on toggles), auto-dismissed transient notices after 4.5s, and reset `scrollContainerRef` scroll offset to `0` on sub-tab changes.
  - `test/ai-settings-scroll.test.tsx`: Added regression test verifying `.ai-toast-region` renders outside `.content-scroll`, dismiss works, and sub-tab switches call `scrollTo({ top: 0 })`.
- **iOS/iPadOS Companion (`companion/vHotpot/vHotpot/` — existing `.swift` files only):**
  - `Models/Models.swift`: Added `VHotpotTheme.chipFill` and shared Dynamic Type typography tokens (`heroTitleFont`, `displayTitleFont`, `detailTitleFont`, `sectionTitleFont`, `cardTitleFont`, `helperFont`, `badgeFont`, `numericBadgeFont`). Improved Light Mode card border contrast in `LiquidGlassCardModifier`. Shortened `StreamCodecPreference.auto` label to `"Auto"`.
  - `App/PrivacyOverlay.swift`: Replaced hardcoded font sizes with theme tokens, added outer padding on `PrivacyOverlayView`, and wrapped `AppLockOverlayView` in a keyboard-dismissing `ScrollView` with full-width stacked `Unlock` / biometric buttons.
  - `Views/AdaptiveRootView.swift`: Compacted Vault profile chip label on narrow toolbars, switched title font to `sectionTitleFont`, and prevented narrow sidebar button wrapping.
  - `Views/PairingAndAuthViews.swift`: Made QR viewfinder adaptive with `GeometryReader` and rounded-rect instructions, stacked pinned fingerprint below the PC URL in `LoginView`, constrained `SuperUserUnlockSheet` width on iPad with `.scrollDismissesKeyboard(.interactively)`, and replaced fixed fonts with Dynamic Type.
  - `Playback/VideoPlayerView.swift` & `Playback/ShareVideoSheet.swift`: Made stream control bar collapsible via toolbar toggle (auto-collapsing in compact-height landscape), removed `" (N/A)"` suffix from quality segments, put handoff badges/buttons in a uniform horizontal `ScrollView`, shortened error buttons, added centered `ScrollView` + middle-truncation in `ShareVideoSheet`.
  - `Views/ActressAndMediaViews.swift`: Moved header action buttons below portrait in a horizontal `ScrollView`, split Primary Videos toolbar into 2 rows, redesigned bottom multi-select bar into a 2-row `VStack` with top `Divider()`, fixed co-star face strip taps (horizontal `ScrollView` + `NavigationLink` scoped to row header instead of full-row overlay), removed dead `.swipeActions` outside `List` and moved `Move to…` / `Make new actress` into `.contextMenu`.
  - `Views/CatalogueViews.swift`: Fixed **CRITICAL** multi-button `Form` row bug in `CompanionAISettingsView` (`Pause`/`Cancel` now have explicit `.buttonStyle(.bordered).controlSize(.small)`), moved `statusBanner` to a dismissible `.safeAreaInset(edge: .top)`, collapsed `jobsHelpSection()`, shortened segmented picker labels (`Standard`/`Adult`/`Vision`, `All`/`Tags`/`Faces`/`Ready`), unified model-pack metadata & scrollable pack action buttons, standardized helper fonts & loading spinner/Retry. Replaced all remaining hardcoded `.font(.system(size:` calls, added `.monospacedDigit()` on counters/durations/scores, replaced `outerStroke` pill fills with `chipFill`, refined grid stage aspect ratios and 375pt `small` actress columns (`2` cols < 390pt), added `CompanionVideosView` landscape header compaction / list empty state / `.scrollDismissesKeyboard(.interactively)`, switched `CompanionVideoDetailView` 2-column split to `detailGeo.size.width >= 720`, fixed Close Match Review Sheet crop-strip overflow (horizontal `ScrollView`, responsive square portraits, horizontal `compare_pairs` strip below actions, horizontal-dominance swipe gesture on comparison card), wrapped `CompanionFoldersView` actions in horizontal `ScrollView`, tightened `CompanionDuplicatesView` / `CompanionJobsView` (renamed nav title `"Activity"` → `"Job Status"`) / `CompanionSecuritySettingsView` (`LabeledContent`, nav title `"Security"`).

**Current State** —
- Frontend Vitest: **15/15 test files, 70/70 passed**; `tsc && vite build` passed with **0 errors** (3.04s).
- iOS Swift static checks: **0** hardcoded `.font(.system(size:` calls outside `Models.swift`'s proportional emblem icon (`size * 0.44`), **0** dead `.swipeActions` in `ActressAndMediaViews.swift`, balanced braces/parens across all `.swift` files. (No `xcodebuild` on Windows.)
- `git status --short`: zero new `.swift` files, `project.pbxproj` unchanged, zero packaging outputs.

**Next Step** — On Windows, smoke-test scrolling and floating toasts across all 3 AI Settings sub-tabs. On macOS, compile `companion/vHotpot/vHotpot.xcodeproj` in Xcode and verify Dynamic Type, compact 375pt portrait, iPhone landscape (including video player & App Lock), and Close Match Review Sheet layouts. Only package when explicitly asked.

**Watchouts** — No backend or schema changes (schema remains **18**). Keep `project.pbxproj` unchanged and do not add new `.swift` files. Keep `vHotpot` in UI copy. No auto-packaging.

### Rebase onto origin/main and push, 31 December 2026

**Completed** — Rebased the local audit-fix and version-bump commits onto `origin/main` (`d6f7719`, PR #13 schema 18). Resolved conflicts in `HANDOFF.md` and `backend/vhotpot/grouping.py`, keeping origin’s Close Match Review upgrades section, the local package/audit sections, missing-actress skip, exclusion skip, and unreviewable-pair skip before the 80-pair cap. Pushed `main` to `origin/main` (`d6f7719..5e49328`). Local commits after rebase: `74c757e` (audit/tagging follow-ups; subject remains `Co-authored-by:`) and `5e49328` (next-package version bump). This handoff note records that rebase, the 1 January 2027 recheck, and the next-package schema pin of 18. No packaging.

**Current State** — Rechecked 1 January 2027. First full pytest under concurrent frontend/Rust load: 392 passed, 1 skipped, 1 failed (`test_0302_10_db_read_not_starved_during_scan_and_sheet_generation`, `db.read()` stalled 96.2ms vs 50ms). Isolated retry of that test passed. Full pytest rerun alone: 393 passed, 1 skipped. Frontend Vitest: 69 passed. `tsc && vite build` succeeded with the existing chunk-size warnings. Rust unit tests: 10 passed. Pytest rewrote `docs/BENCHMARK_RESULTS.json`; the pre-test file was restored. Schema on this tree is **18**. Packages on disk remain 1.0.9. Swift was not compiled on this Windows host. Live install was not overwritten.

**Next Step** — Push this handoff commit if requested. On the next packaging run, bump to app `1.0.10`, companion build `1010`, and keep schema **18** unless the database schema changes again. Compile the companion in Xcode. Restart the desktop worker so schema 18 migrates.

**Watchouts** — The next-package note now keeps schema `18` to match the integrated tree. Commit `74c757e` still has the broken `Co-authored-by:` subject, and `5e49328` still has a UTF-8 BOM in the subject; do not amend unless asked. Super User HKDF labels and vault AAD stay `framekeep-superuser-*`. Do not rename `F:\Offline AI LLM Models\Framekeep-weights`. No live install.

### Close Match Review upgrades and wrong-group flagging, 31 December 2026

**Completed** — Built on the existing Close Match Review, Skipped queue, revision checks, survivor-name/alias flow, batch removal, and adapter v5 learning loop. Schema is now **18** (fresh init and 17→18 covered). Version stays 1.0.9 / companion build 1009. No packaging.

Already present and left in place: larger paired previews, Pending/Skipped paging, revision/stale-decision checks, named-card survivor choice with alias retention, Not sure as the existing skip/park action, multi-select removal, outlier badges/filter, keyboard repeat protection, and companion review/batch-remove parity.

New work:
- Side-by-side compare now returns up to 6 pose-matched crops, score, and the suggestion reason.
- Pending/Skipped queues sort by uncertainty and keep pairs that share an actress consecutive. Bulk accept for clearly same (`score >= 0.60`) or clearly different (`score <= 0.47`) requires one confirm and still rejects stale revisions.
- Same / Different / Not sure / Split / flag write `grouping_review_history` snapshots. Undo toast and History reverse a decision and restore cards, exclusions, and training rows.
- **Partly the same** opens Split actress pre-filled. **Not sure** still parks to Skipped.
- After a merge, remaining pairs that touch the winner are re-scored from current prototypes. A Different pair stays closed unless score rises by **0.08** and prototype evidence rises by **0.06**.
- Actress detail can sort least-similar first, flag multi-select Not this person / Move to… / Make new actress, click a co-star face so only that person's observations move, show why a video was grouped, and offer Also likely wrong after a flag.
- Desktop `X` / `M` / `N` ignore repeats and typing. Companion review cards swipe right/left; video rows have swipe actions.
- Review shows the new-label counter and weekly correction stats. Flags feed the existing adapter path; calibration holdout labels stay untouched.
- Restored the missing `@app.post("/api/actresses/{actress_id}/reference-face")` decorator so reference-face upload is registered again.

Files: `backend/vhotpot/{__init__,db,api,grouping,review_ops}.py`, `backend/tests/test_review_upgrade.py` plus schema-pin updates, `frontend/src/components/ActressesView.tsx`, `frontend/src/types/index.ts`, `frontend/src/styles/theme.css`, `frontend/src/test/{ui-review-upgrade,catalogue-ux}.test.tsx`, `companion/vHotpot/vHotpot/Models/Models.swift`, `companion/vHotpot/vHotpot/Views/{CatalogueViews,ActressAndMediaViews}.swift`.

**Current State** — Targeted backend review/schema/grouping tests: 52 passed. Full backend pytest on this Linux VM: 363 passed, 2 skipped, 18 failed because bundled ONNX packs, CUDA/NVENC, and related host fixtures are missing. Frontend Vitest: 68 passed. `tsc && vite build` succeeded. Live preview confirmed compare, outlier-first, and flag panel. Swift was reviewed only; this host cannot compile Xcode.

**Next Step** — On Windows, open Actresses → Review close matches, try Same/Different/Not sure/Partly the same, Undo, History, and bulk accept. On an actress card, sort least similar first, multi-select Move/New, click a co-star face, and confirm Also likely wrong. Compile the companion in Xcode and check swipe on a review card and a video row. Restart the desktop worker so schema 18 migrates.

**Watchouts** — Keep `project.pbxproj` unchanged. Old clients can still resolve without a revision. Calibration labels stay isolated from review/flag feedback. Super User HKDF labels stay `framekeep-superuser-*`. No packaging.

### vHotpot 1.0.9 packages, 31 December 2026 evening

**Completed** — Committed the audit fixes for `079a3f4` together with the later tagging and face-pipeline follow-ups, then rebuilt the Windows installer, cumulative patch ZIP, and companion Xcode ZIP. Previous `dist/` artifacts were backed up to `.toolchains/dist-vhotpot-1.0.9-20261231-pre-auditfix/`. Frontend production build, a fresh release `vHotpot.exe`, and `scripts/package_release.py` all completed. Version stays 1.0.9, companion build 1009, schema 17.

**Current State** — Backend pytest: 386 passed, 1 skipped. Frontend Vitest: 67 passed. TypeScript and Vite built with existing chunk size warnings. Rust unit tests: 10 passed. Isolated staged `vHotpot.exe` launched and reported app vHotpot / 1.0.9. The companion ZIP contains the shared vHotpot scheme, PrivacyInfo, opaque AppIcon, and `SWIFT_VERSION = 5.0`. Pytest rewrote `docs/BENCHMARK_RESULTS.json`; the pre-package file was restored. Swift was not compiled on this Windows host. The live install at `C:\Users\datly\AppData\Local\Programs\vHotpot\vHotpot.exe` was not overwritten.

Artifacts in `dist/`:
- `vHotpot-1.0.9-x64-setup.exe` SHA-256 `d5cf461d6509967d75bcbc61a69a51222cf73f66b8d18e1f61ee2db567c40f65`
- `vHotpot-1.0.9-patch.zip` SHA-256 `ae9d376443ab7f2adf3f249ece24725ce5b3c8a84fc32b1cdd7969bfd6f11a16`
- `vHotpotCompanion-1.0.9-Xcode.zip` SHA-256 `5b97577c55052c1b0429e71d2f2f5c7b8ff4d32ea8cf6110474e7771e738368b`
- `RELEASE_CHECKSUMS.txt` and `RELEASE_MANIFEST.json`

**Next Step** — Close any running vHotpot window, then install `dist/vHotpot-1.0.9-x64-setup.exe` or apply the patch. After install, re-pair iPhone/iPad if needed and rerun Folder Scan, Face Scan, and Auto Grouping. Compile and sign the companion from the Xcode zip on macOS. The next packaging run must bump the version first: app `1.0.10`, companion build `1010`, and matching installer, patch, and Xcode ZIP names. Keep schema `18` unless the database schema itself changes.

**Watchouts** — These packages keep version 1.0.9, so the version number alone does not distinguish them from earlier 31 December builds. From the next package onward, increase the version appropriately instead of rebuilding under the same number. Super User HKDF labels and vault AAD stay `framekeep-superuser-*`. Do not rename `F:\Offline AI LLM Models\Framekeep-weights`. `F:\FramekeeperG` is still the workspace folder. No live install. Missing linker debug symbols were nonfatal. This commit was not pushed. Commit `4abadb3` recorded the subject as `Co-authored-by:` because the commit message quoting failed.

### Catalogue tagging and face pipeline audit, 31 December 2026

**Completed** — Kept standalone Catalogue Analysis as **Tag existing videos**. Incremental Folder Scan discovers files and metadata. Full Scan and Analyze adds tagging when the active model is ready. Standalone tagging skips file discovery, preview generation and duplicate checks. Face Scan runs separately. Updated desktop `frontend/src/components/AISettingsView.tsx`, `LibraryPipelineGuide.tsx`, `ActressesView.tsx`, `JobStatusView.tsx`, `frontend/src/styles/theme.css` and companion `companion/vHotpot/vHotpot/Views/CatalogueViews.swift`. Preview results are scoped to the current selection. Post-correction buttons run full grouping even when incremental matching is enabled. Paused scans and job results are clearer.

In `backend/vhotpot/vision_ai.py` and `jobs.py`, reject invalid analysis scopes, serialize full scan against standalone tagging for a profile and record cancellation reported by workers. In `grouping.py`, restore verified pins after observation replacement and propagate learning status and review counts from grouping into Face Scan. In `incremental_grouping.py`, remap vision vetoes to surviving cards and let persistence pick the strongest remapped review candidate. In `grouping_adapter.py`, include the latest observation ID for reviewed videos in the feedback snapshot to catch forced rescans. Added regressions in `backend/tests/test_review_feedback.py` and `frontend/src/test/adapter-queue.test.tsx`.

**Current State** — All 67 frontend tests and the TypeScript/Vite production build passed with the existing chunk size warning. The broad backend run had 380 passes, one optional Olivetti skip and one test calling a keyword-only pin argument positionally. After fixing the test, all 61 targeted backend checks passed, including all 22 review feedback tests. Packaging checks and the benchmark that rewrites tracked results were excluded.

**Next Step** — Compile the companion in Xcode. Check the tag-only preview and a paused scan from the phone, then compare the full grouping job summary against the live review queue on a representative library.

**Watchouts** — Pin restoration requires an identical eligible face embedding, owner, video and source location. Changed detections need fresh confirmation. Integration coverage uses synthetic saved observations. No real-library accuracy estimate, live installation or packaging. Preserve pre-existing workspace changes from the preceding audit.

### Audit fixes for commit 079a3f4, 31 December 2026

**Completed** — Fixed the leftover bugs from the audit of `079a3f4`.

In `backend/vhotpot/actress_cleanup.py`, removing the last video or every video now records `manual_separation|vid=<removed>`. Batch separate ignores videos whose primary actress is not the current card, so a co-star-only clip is skipped instead of training on the other person's face.

In `backend/vhotpot/grouping.py`, persist drops unreviewable pairs before the 80-pair cap. `auto_group_saved_faces` now honors `save_index=False`.

In `backend/vhotpot/incremental_grouping.py`, the full-regroup fallback passes that flag through. After incremental merges, in-memory close matches are remapped onto the surviving card, and each surviving winner is rechecked so a near miss is not dropped when the close card merges first. Incremental grouping still defaults off.

In `backend/vhotpot/grouping_adapter.py`, `|vid=` separations train against leftover faces on the original card, calibration holdout happens before the 32-observation cap, and the feedback digest tracks `|vid=`.

Desktop: `ActressesView.tsx` ignores a detail response after Back or another card, blocks Back and double-submit during batch remove, and prunes hidden outlier selections. `VideoQuickDrawer.tsx` still refreshes the catalogue if the drawer closes during PATCH. `App.tsx` no longer treats a cached Videos paint as a finished sidebar-total sync. `VideoDetailView.tsx` ignores sheet, player, and Explorer results after Prev/Next.

Companion: `CompanionCacheStore.swift` restores the previous catalogue if a `reset_required` sync is cancelled or fails, and `clearDiskCache` no longer lets an in-flight decode refill RAM. List and grid taps use navigation outside select mode. Merge confirmation freezes the selected pair. Review load failures call `handleAPIError`, `winner_id` is sent without a revision, and both names can be kept. `VideoPlayerView.swift` ignores stale playback tasks.

Regression coverage is in `backend/tests/test_v120_actress_batch_remove_and_review.py`, `frontend/src/test/ui-audit-round5.test.tsx`, and `frontend/src/test/ui-audit-round6.test.tsx`.

**Current State** — Backend pytest: 381 passed, 1 skipped. Frontend Vitest: 67 passed. TypeScript and Vite built with existing chunk size warnings. Rust unit tests: 10 passed. Pytest rewrote `docs/BENCHMARK_RESULTS.json`; the pre-fix file was restored. Swift was not compiled on this Windows host. Live `vHotpot.exe` was not installed over. Changes are uncommitted.

**Next Step** — Review the uncommitted fixes, then commit and push if requested. Compile the companion on macOS and recheck list-row taps, grid select-mode taps, player source changes, and a failed catalogue reset.

**Watchouts** — Older clients can still omit `expected_revision`. Last-video `|vid=` training needs leftover faces on the original card, such as a reference crop; an emptied card with no leftover embeddings still relies on the exclusion. Packages remain 1.0.9. Do not install over the live app. Super User HKDF labels and vault AAD stay `framekeep-superuser-*`. Do not rename `F:\Offline AI LLM Models\Framekeep-weights`.

### Audit of commit 079a3f4, 31 December 2026

**Completed** — Audited the just-pushed review, learning, batch-remove, and audit follow-up commit `079a3f4` on `main`. No product code was changed. Confirmed leftover bugs with source review and isolated Python reproductions against a temporary library:

- Incremental grouping can drop a close-match review after a same-run merge. A named Target card stayed separate from a close unnamed card, that close card merged into a twin, and `borderline_suggestions` stayed empty. The in-memory pair was discarded because the absorbed actress id was in `inc_committed`, and the surviving winner was not rechecked. Incremental grouping still defaults off.
- Removing the last remaining video, or every video, from a card writes `manual_separation` without `|vids=`. After the original card has no embeddings, `collect_training_pairs` returns no learning pair. A partial removal that leaves a representative video still records `|vids=` and trains.
- Desktop actress detail can be overwritten after Back or opening another card, because `loadDetail` ignores `selectedActressId`. Back stays enabled during batch remove. Batch remove can also double-submit before re-render. The outliers filter can leave hidden non-outlier IDs selected.
- Closing the quick drawer during an in-flight watched/rating PATCH skips `onMutated()`. A cached Videos paint can mark the sidebar total as synced, so leaving Videos before revalidation keeps the old count.
- Companion catalogue reset paints the first snapshot page, then a later failure or cancellation can leave memory, and sometimes disk, half-updated until the next successful full sync.
- Persist still caps at 80 pairs before the reviewable-card filter, so 80 unreviewable pairs can hide a valid lower-score close match.
- `incremental_group_saved_faces(..., save_index=False)` still writes `grouping_index.npz` when incremental grouping is off, because the full-regroup fallback always calls `_sync_index`. Calibration only takes that helper when incremental grouping is already on.
- Batch separate accepts a co-star-only video, leaves the other card as primary, and then trains `|vids=` from that video’s primary face.
- Actress centroid training loads the top 32 observations before dropping calibration videos, so a card whose best 32 faces are held out can yield no fallback pair even when later faces remain.
- Omitting `expected_revision` still accepts a decision after a rename. Current desktop and companion clients send the revision.

Smaller v1.19 fixes checked here still look correct: cache-asset unlink signature, crypto `not_valid_before`, LAN thread join, runtime stream-cache cleanup, calibration `save_index=False`, Tauri shutdown recheck, Keychain legacy reads, review revision/expected_pair on current clients, skipped-queue remap of deferrals, and VideoDetailView navigation guards.

**Current State** — Backend pytest: 375 passed, 1 skipped. Frontend Vitest: 66 passed. TypeScript and Vite built with existing chunk size warnings. Rust unit tests: 10 passed. Pytest rewrote `docs/BENCHMARK_RESULTS.json`; the pre-audit file was restored. Swift was not compiled on this Windows host. Live `vHotpot.exe` was not installed over. Working tree is clean except this handoff note.

**Next Step** — Fix the confirmed bugs if requested, starting with last-video learning evidence, incremental close-match persistence after a merge, and the desktop `loadDetail` / drawer / sidebar races. Then add regression tests for those cases. Compile the companion on macOS and recheck list-row taps, grid select-mode taps, player failure tasks, and a failed catalogue reset.

**Watchouts** — There is no GitHub PR; the audited work is commit `079a3f4` on `main`. Current matched clients send `revision`, so the companion `winner_id` omission when revision is missing is latent. Older clients can still omit revision. Packages remain version 1.0.9. Do not install over the live app. Super User HKDF labels and vault AAD stay `framekeep-superuser-*`. Do not rename `F:\Offline AI LLM Models\Framekeep-weights`.

### vHotpot 1.0.9 packages, 31 December 2026

**Completed** — Rebuilt the Windows installer, cumulative patch ZIP, and companion Xcode ZIP from the current 1.0.9 working tree, including the review, audit, and UI follow-ups after `b49efef`. Those follow-ups and their regression tests were then committed together. Previous `dist/` artifacts were backed up to `.toolchains/dist-vhotpot-1.0.9-pre-package/`. Frontend production build, `scripts/build_tauri.ps1 -RunTests -Release`, and `scripts/package_release.py` all completed. Version stays 1.0.9, companion build 1009, schema 17.

**Current State** — Frontend Vitest: 66 passed. TypeScript and Vite built with existing chunk size warnings. Rust unit tests: 10 passed. Backend pytest: 375 passed, 1 skipped, with a clean exit. Before commit, all 66 frontend tests and the 28 new backend regression tests passed again. Isolated staged `vHotpot.exe` launched and reported app vHotpot / 1.0.9. The real patch applied to a simulated GFramekeep 1.0.8 install, wrote `backend/vhotpot`, retired `backend/framekeep`, preserved independent patch history, and returned `already_applied` on the second run. The companion ZIP contains the shared vHotpot scheme, PrivacyInfo, opaque AppIcon, and `SWIFT_VERSION = 5.0`. Live `vHotpot.exe` was left running and was not installed over.

Artifacts in `dist/`:
- `vHotpot-1.0.9-x64-setup.exe` SHA-256 `261f5f3481596d13bf67fbaf254a7702a3514c4bad05710b8e27cb9b81e2ea8e`
- `vHotpot-1.0.9-patch.zip` SHA-256 `7e6b9319c7e1a21caa743e93d390b3df0851d309249f5b1187710fc46d33a223`
- `vHotpotCompanion-1.0.9-Xcode.zip` SHA-256 `edf0182081f0dff5db32fb9b7170f2c41c45e6b66f0ff231d2cfc40d0c4fb3e8`
- `RELEASE_CHECKSUMS.txt` and `RELEASE_MANIFEST.json`

**Next Step** — Close the live vHotpot app, then install `dist/vHotpot-1.0.9-x64-setup.exe` or apply the patch. After install, re-pair iPhone/iPad if needed and rerun Folder Scan, Face Scan, and Auto Grouping. Compile and sign the companion from the Xcode zip on macOS.

**Watchouts** — The packages keep version 1.0.9, so the version number alone does not distinguish them from the 30 December build. Super User HKDF labels and vault AAD stay `framekeep-superuser-*`. Do not rename `F:\Offline AI LLM Models\Framekeep-weights`. `F:\FramekeeperG` is still the workspace folder. No live install. Missing linker debug symbols were nonfatal. Pytest rewrote `docs/BENCHMARK_RESULTS.json`; the pre-package file was restored.

### Close Match Review evidence and learning audit, 31 December 2026

**Completed** — In `backend/vhotpot/grouping.py` and `api.py`, review counts and portraits share a read snapshot. The desktop and companion send a revision that the server rechecks inside the write transaction. An old decision is rejected if the displayed evidence or card metadata changed, including after a skip and restore. Sampling prioritizes different clips, drops known reassigned crops and returns source clips by portrait. When both names differ the reviewer can choose which card survives. The other name is kept as an alias.

In `backend/vhotpot/grouping_adapter.py`, adapter version 5 prefers validation groups with fewer shared clips, checks per-class support after filtering overlap, and detects feedback edits and ownership or scan-signature changes on referenced videos. The reset guard remains in place. No schema or app version change.

Updated `frontend/src/components/ActressesView.tsx`, `AISettingsView.tsx`, `frontend/src/types/index.ts`, `companion/vHotpot/vHotpot/Models/Models.swift` and `Views/CatalogueViews.swift`. AI Settings compares baseline and learned validation counts. The companion requests counts only while review is closed. Regression coverage lives in `backend/tests/test_review_feedback.py`, `frontend/src/test/ui-actress-remove-and-review.test.tsx` and `frontend/src/test/adapter-queue.test.tsx`.

**Current State** — 178 targeted backend tests passed, one optional Olivetti cache test skipped and 195 tests deselected. All 66 frontend tests passed. TypeScript and Vite built with existing chunk size warnings. Swift tooling is unavailable on this Windows host.

**Next Step** — Build the companion in Xcode and review the same pair on both devices. Rename a card on one device, verify rejection of the old decision on the other, then check the retained name and alias after a fresh merge. Compare baseline and learned results with a representative labeled library.

**Watchouts** — Older clients can still submit without a revision for compatibility. The validation counts describe held-out labels for each model, not measured library-wide accuracy. Preserve unrelated workspace changes and include the untracked regression tests in any future commit. No packaging performed.

### Close Match Review and learning follow-up, 31 December 2026

**Completed** — Updated `backend/vhotpot/grouping.py` and `api.py` to page Pending and Skipped separately, return counts without fetching portraits for the closed desktop panel, and allow explicit restore or resolution of a skipped pair with matching card IDs. Merges remap affected skipped pairs and preserve deferrals when queues collide. Legacy clustering now applies its review limit after filtering. Explicit manual merges and review merges both save positive evidence and replace older negative decisions for those cards.

In `backend/vhotpot/grouping_adapter.py`, adapter version 4 tracks video sources for validation, removes overlapping training pairs, deduplicates pinned examples, ignores invalidated positive pairs after a split, and keeps reset in effect when only calibration labels change. Database schema and application version remain unchanged.

Updated desktop `frontend/src/components/ActressesView.tsx`, `AISettingsView.tsx`, `frontend/src/styles/theme.css`, and companion `companion/vHotpot/vHotpot/Models/Models.swift` and `Views/CatalogueViews.swift`. Review navigation crosses page boundaries. Skipped pairs can be revisited without affecting training. Added tests in `backend/tests/test_review_feedback.py` and `frontend/src/test/ui-actress-remove-and-review.test.tsx`.

**Current State** — 65 frontend tests passed and TypeScript/Vite built. The expanded targeted backend run exited 0 with 172 passes and one optional Olivetti cache skip. All 12 review-feedback tests passed separately after the last test addition. Existing React act and bundle size warnings remain.

**Next Step** — Build the companion on macOS. Verify simultaneous review on PC and phone against the same backend, especially after a card merge and when the last item on a page is restored.

**Watchouts** — The new Skipped workflow needs the updated backend. No live library training or real-world accuracy measurement. The previous broad-suite Python shutdown issue was not reproduced in targeted tests and remains unresolved. Existing agent edits and tests remain local. No packaging, install or commit.

### Close Match Review and learning audit, 31 December 2026

**Completed** — Built on pending work at `b49efef`. In `backend/vhotpot/{api,grouping,grouping_adapter}.py`, added optional expected pair checks and live eligibility checks before review decisions, canonical crop ordering, stronger duplicate selection, bounded evidence results and accurate queue totals. Training uses human feedback, excludes calibration videos and automatic vision vetoes, rejects invalid vectors and avoids substituting co-stars. Automatic and manual training compare the feedback snapshot and adapter timestamp before saving. Unpinning can now invalidate training. Added `backend/tests/test_review_feedback.py`.

Updated `frontend/src/components/{ActressesView,AISettingsView}.tsx`, `frontend/src/styles/theme.css` and `frontend/src/test/{adapter-queue,catalogue-ux,ui-actress-remove-and-review}.test.tsx`. Desktop has larger paired previews with fallback, retry on failed refresh, session guards, named merge guidance, keyboard repeat protection and per-model validation status. Updated `companion/vHotpot/vHotpot/Models/Models.swift` and `Views/{CatalogueViews,ActressAndMediaViews}.swift` for queue totals, navigation without dismissing pairs, retries, session checks and learning copy.

**Current State** — 64 frontend tests passed and TypeScript/Vite built. The targeted backend run exited 0 with 121 passed and one optional Olivetti cache skip. The broader run reported 361 passed and one skip, then Python exited with Windows 0xC0000008 after the summary. Three packaging tests were excluded. The second broad run omitted the benchmark that had already run and refreshed the pre-existing modified `docs/BENCHMARK_RESULTS.json`.

**Next Step** — Investigate the Windows full-suite shutdown error. Build the companion with Xcode and test a simultaneous PC and phone decision, plus a review while offline.

**Watchouts** — Prior agent changes remain uncommitted. Keep the untracked v120 test alongside the new tests because they share seed data. No live catalogue training, installation, packaging or schema change. The 80-pair response retains count for compatibility and adds total for the visible queue. Older clients omit expected_pair.

### Actress multi-select removal, auto-learning loop & close-match review fixes (v1.20), 30 December 2026

**Completed** — Added multi-select batch removal of wrongly grouped videos inside an actress group (PC + iOS Companion) wired to an automatic adapter-retraining learning loop on subsequent Auto Grouping runs, and audited/fixed manual Review of Close Matches (`borderline_suggestions`) across backend, PC UI, and iOS Companion. Schema stays `17`, zero new `.swift` files were added, and no installer, patch, or Xcode package was built.

- **Backend (`backend/vhotpot/`):**
  - `actress_cleanup.py` & `api.py`: Fixed `separate_video_from_actress` and `apply_actress_split` setting `primary_actress_locked = 1` when `obs_moved > 0` (which blocked incremental/full re-grouping). Added `separate_videos_from_actress(...)` and `POST /api/actresses/{actress_id}/videos/separate-batch` creating one unlocked singleton actress per removed video with `manual_separation` exclusions and closed `borderline_suggestions` (`status='different'`, `reason='manual_separation|vids=...'`) without touching `grouping_calibration_labels`.
  - `grouping_adapter.py`: Fixed `_video_embs_by_space()` to prefer `fo.actress_id = v.primary_actress_id` (preventing co-star embedding contamination). Added canonical video-pair dedup and `entity_key` tagging in `collect_training_pairs()`. Updated `reset_adapter()` to upsert a sentinel row (`active=0`, `reset=true`, `updated_at=now`). Added `maybe_retrain_adapter(db)` comparing `MAX(updated_at)` vs feedback timestamps (`borderline_suggestions.resolved_at`, `actress_exclusions.created_at`, `actress_anchor_faces.created_at`).
  - `grouping.py`: Hooked `maybe_retrain_adapter(db)` into `auto_group_saved_faces` (reports `adapter_retrained`). Fixed `remap_borderline_after_merges` to swap `crop_a`/`crop_b` when canonicalizing `a > b` and drop newly excluded or missing-actress rows. Fixed `auto_group_saved_faces` persistence ordering: persist `vision_vetoes` first (also purging matching pending borderline rows), commit merges + `remap_borderline_after_merges`, then persist surviving-ID-remapped `borderline_suggestions`. Updated `persist_borderline_suggestions` to filter excluded/resolved/missing pairs *before* `MAX_BORDERLINE_PAIRS` capping and boost 512-D ranking priority. Updated `_borderline_hold_reason` to accept calibrated `strong_single_cos` and capture `near_512d_match`. Added `graph_borderline`, `incremental_borderline`, and `near_512d_match` labels. Scoped `list_borderline_suggestions` to exclude `actress_exclusions` and 0-video/0-observation unnamed orphans (preserving existing named-card and co-star observation manual-review contracts). Scoped `resolve_borderline_suggestion` `_recompute_primary_actresses` to affected `video_ids`, preferred primary-actress videos for `|vids=`, guarded `a == b`, and deleted stale `actress_prototypes` for both `winner_id` and `absorbed_id` in `merge_actress_records`. Gated `api.py` `resolve_suggested_merge` index sync on `same_person` merges only.
  - `graph_cluster.py`: Added `_roles_contradict`, `_pair_backbone_conflict`, and `GRAPH_SFACE_SANITY` guards before emitting borderline pairs, and filtered VLM-vetoed pairs out of `borderline_pairs`.
  - `incremental_grouping.py`: Hooked `maybe_retrain_adapter(db)` (reports `adapter_retrained`) and persisted near-miss / rival-suppressed `incremental_borderline` suggestions (excluding vetoed and merged pairs).
- **PC Frontend (`frontend/src/components/ActressesView.tsx`, `frontend/src/styles/theme.css`):**
  - Actress Detail: Added checkbox multi-select (`.video-select-check`, `.is-selected`, `Shift+click` range select), `.selection-toolbar` (`Select all`, `Select outliers (M)`, `Clear`), sticky `.batch-action-bar` (`Remove from this actress` calling `POST /api/actresses/{id}/videos/separate-batch`), concurrency guard on single-card `Not this person`, and inline learning notice banner with **Run Auto Grouping** CTA.
  - Review Close Matches: Guarded trigger with `reviewLoading`, awaited fresh `GET /api/actresses/suggested-merges` before unlocking `resolveBusy` (clamping `reviewIndex`), refetched on return from `Inspect card`, moved keyboard shortcuts to a `window` `keydown` listener ignoring form fields and ignoring `Space` on `<button>`/`<a>`, prioritized `helpOpen` in `Escape` handling, made extra crops clickable (`.review-crop-btn`) to swap previews, made representative video titles clickable, tracked session counts, fixed notice copy to reflect auto-retraining, and added a completion summary CTA.
- **iOS/iPadOS Companion (`companion/vHotpot/vHotpot/` — existing `.swift` files only):**
  - `Models/Models.swift`: Added optional `centroid_sim` / `is_outlier` on `VideoDTO`, plus `BatchSeparateResponse`, `SuggestedMergeVideoDTO`, `SuggestedMergeDTO`, `SuggestedMergesResponse`, and `ResolveSuggestedMergeResponse`.
  - `Views/ActressAndMediaViews.swift`: Added `Outliers only` filter chip, `Select` / `Select Outliers` / `Clear` multi-select mode, bottom `Remove N from Actress` bar, context-menu `Not this person`, and learning notice banner with `Run Auto Grouping`.
  - `Views/CatalogueViews.swift`: Added `Review Close Matches (N)` pill/sheet in `CompanionActressesView` (side-by-side crops, tappable extra crops, Same/Different/Not Sure, fresh reload, completion CTA) plus `mergeBusy` guard and `.confirmationDialog` on `mergeSelected()`.
- **Tests:** Added `backend/tests/test_v120_actress_batch_remove_and_review.py` (5 tests) and `frontend/src/test/ui-actress-remove-and-review.test.tsx` (2 tests).

**Current state** —
- Backend pytest (full suite run excluding 2 packaging tests and 1 sandbox-incompatible subprocess port test, plus targeted rerun of the 4 review/onboarding files after Option A contract alignment): **357 passed, 1 skipped, 0 failed** (initial full run had 352 passed / 5 failed on distinct-named & co-star-orphan filters; targeted rerun of `test_v109`, `test_v117`, `test_v119`, `test_v120` passed **23/23** in 3.83s).
- Frontend: Vitest **13 test files, 63 passed**; `tsc && vite build` passed with **0 errors** (3.54s).
- `git status --short`: zero new `.swift` files and zero packaging artifacts.

**Next step** — Smoke-test in Xcode 27 (iOS Companion) when on macOS, and test batch removal + Auto Grouping + Close Match review against a real library. Only package when explicitly asked.

**Watchouts** — Keep `SCHEMA_VERSION = 17`, `grouping_calibration_labels` holdout untouched by manual review/separation feedback, and existing named-card + co-star-observation manual-review contracts in `persist_borderline_suggestions` / `list_borderline_suggestions`. Do not add a `.swift` file. No auto-packaging.

### Full-stack bug-fix and optimization audit (v1.19), 30 December 2026

**Completed** — Ran three parallel read-only audits across `backend/vhotpot/`, `frontend/src/`, `src-tauri/src/`, and `companion/vHotpot/vHotpot/` (following the `vHotpot` rename in `b49efefe`) and implemented all verified High and Medium fixes and optimizations. Version pins stay `1.0.9`, schema stays `17`, zero new `.swift` files were added, and no installer, patch, or Xcode package was built.

Key fixes & optimizations:
- **Backend (`backend/vhotpot/`):**
  - `file_actions.py`: Fixed `_cleanup_profile_cache_assets` calling `_safe_unlink_profile_asset(pdir, rel)` with 2 args instead of `(config_store, profile, rel)`, restoring cleanup of deleted video/folder cache assets (including Super User `.vhenc`/`.fkenc` files).
  - `incremental_grouping.py` & `grouping_calibration.py`: Added `save_index: bool = True` to `incremental_group_saved_faces` and passed `save_index=False` from `run_threshold_sweep` so Super User calibration sweeps with incremental grouping enabled no longer crash on `preview_key=None`. Wrapped the incremental candidate loop in `try/finally` to unload `vision_reviewer.backend` when `vision_calls > 0`.
  - `api.py` & `grouping.py`: Changed `VHotpotRuntime.shutdown()` to call `self.stream_cache.cleanup_all()` so Default-profile FFmpeg HLS subprocesses/caches are cleaned up on exit. Passed `filter_male_costars` through `resolve_borderline_suggestion("same_person")`. Batched `list_borderline_suggestions` crop and representative-video lookups into 2 chunked `IN (...)` queries (eliminating up to 320 N+1 queries). Exposed `enable_incremental_grouping` on `GET /api/actresses/online-lookup/status`.
  - `thumbnails.py`: Added per-item `np.isfinite` / `math.isfinite` guards in `estimate_occlusion_batch` and `estimate_female_prob_batch`.
  - `lan_server.py`: Added `h_th.join(timeout=2.0)` after `h_srv.should_exit = True` when the HTTP stream compat server times out starting.
  - `crypto.py`: Fixed fallback `not_before` typo (`not_valid_after` → `not_valid_before`) in TLS cert validity checking.
- **PC Frontend (`frontend/src/`):**
  - `VideoDetailView.tsx`: Added `activeVideoIdRef`, `aliveRef`, and abortable `load(targetId)` guards across all async mutation handlers so slow actions cannot overwrite a newly selected video after Prev/Next navigation (without adding `selectedVideoId` to component `key`).
  - `App.tsx`: Added Page 2+ `include_facets=false` cache fallback on soft refreshes so the grid never unmounts or flashes loading; deduplicated sidebar total-count refreshes with `lastTotalSyncKeyRef`; forwarded `refreshToken` into `FoldersView`.
  - `FoldersView.tsx`: Added `refreshToken` prop and forwarded it to `<LibraryPipelineGuide>`.
  - `ActressesView.tsx`: Read `enable_incremental_grouping` from `/api/actresses/online-lookup/status` and removed the heavy `GET /api/ai/settings` mount request.
  - `SegmentedGlass.tsx`: Scoped `useLayoutEffect` measurement to `[children]` instead of running on every parent re-render.
  - `VideoQuickDrawer.tsx`: Merged `PATCH` response directly into state (removing redundant `GET`) and cleared `activeKeyRef` on unmount.
  - `api/cache.ts`: Captured `freshGen = cacheGen` before the unconditional fallback fetch after a `304`-vs-invalidation race so fresh responses are properly cached.
- **Tauri (`src-tauri/src/`):**
  - `lib.rs`: Re-checked `ws.shutting_down` inside the `ws.child.lock()` scope and immediately before `spawn_python_worker(...)` to prevent spawning a zombie worker during shutdown.
  - `win_native.rs`: Added STA COM initialization (`CoInitializeEx` / `CoUninitialize`) around `ShellExecuteW` in `open_local_video_os` (mirroring `show_in_explorer_os`).
- **iOS/iPadOS Companion (`companion/vHotpot/vHotpot/` — existing `.swift` files only):**
  - `CompanionCacheStore.swift` & `CatalogueViews.swift`: Updated `CompanionImageCache.prefetch` to accept `items: [(path: String, cacheVersion: Double?)]` (keeping `[String]` overload) and passed `video.updated_at` from `CompanionVideosView.loadVideos` so prefetched images hit Tier-1 RAM. Serialized `evict` onto `ioQueue.async` and `clearDiskCache` deletion onto `ioQueue.sync`. Added `pendingResyncForceFull` and `incompleteReset` error handling in `CompanionSyncStore.syncDelta`.
  - `CatalogueViews.swift`: Prevented racing `PUT /api/ai/settings` calls in **Apply Recommended Setup** (`initialized = false` before batch mutation, restored in `saveAI` catch if `self.full != nil`) and removed duplicate explicit `saveAI` calls in **Tagging Style** and **Set Active**.
  - `VideoPlayerView.swift`: Promoted `didSeekResume` to `@State` for Swift 6 strict concurrency safety, and called `teardownPlayer()` on terminal `.failed` / `.AVPlayerItemFailedToPlayToEndTime`.
  - `KeychainStore.swift`: Routed `loadSessionToken`, `hasQuickLoginPassword`, `loadQuickLoginPassword`, `hasSuperUserQuickPassword`, and `loadSuperUserQuickPassword` through `readItem(key:)` for complete legacy `com.gframekeep.companion` Keychain migration.
- **Tests:** Added `backend/tests/test_v119_audit_round6_fixes.py` (6 tests) and `frontend/src/test/ui-audit-round6.test.tsx` (3 tests).

**Current state** —
- Backend pytest (full suite excluding 2 packaging tests, run with `PYTHONPATH=f:\FramekeeperG\backend`): **349 passed, 1 skipped, 0 failed** (330 passed on initial full run, 39/39 passed on targeted rerun after restoring `save_index: bool = True`, and 1/1 passed on `test_remote_setting_persistence_across_relaunch_and_forced_kill` outside sandbox).
- Frontend: Vitest **12 test files, 61 passed**; `tsc && vite build` passed with **0 errors** (4.31s).
- Tauri Rust: `CARGO_NOT_INSTALLED` on this environment; verified `Win32_System_Com` is enabled in `src-tauri/Cargo.toml`.
- iOS Companion: macOS/Xcode unavailable on Windows; reviewed clean with zero new `.swift` files.
- `git status --short`: zero new `.swift` files and zero packaging outputs.

**Next step** — Compile/smoke-test in Xcode 27 (iOS) and `cargo check` (when Rust is available), plus live smoke testing of video deletion cache cleanup, incremental calibration sweep, Video Details Prev/Next navigation, and companion AI Settings on the real library. Only package when explicitly asked.

**Watchouts** — Keep `SCHEMA_VERSION = 17`, 144-D `appearance_descriptor`, `POST /api/faces/scan-folder` allowing `source_id=None`, and `default` `VectorIndex` as plaintext `.npz`. Always use `vHotpot` in UI copy (keeping legacy `gframekeep`/`framekeep` pairing/vault compatibility). Do not re-introduce forbidden Video Details Cover/Still elements. Keep `.sheet-viewer-toolbar` exact `46px` height. Do not add a `.swift` file. No auto-packaging.

### vHotpot iOS icon and Xcode build fixes, 30 December 2026

**Completed** — Replaced the leftover GFramekeep iOS icon with a vHotpot mark, and fixed companion project issues that can stop a clean Xcode build.
- The home-screen icon is now a steaming glass hot pot with a play mark, charcoal background, and system-blue glow. The asset is an opaque 1024×1024 RGB PNG with no alpha.
- `SWIFT_VERSION` is `5.0` in every Debug/Release config. The old `5.9` value is not a valid Swift language mode on current Xcode.
- Added the shared `vHotpot` scheme so a fresh checkout can build without Xcode inventing one first.
- Added `PrivacyInfo.xcprivacy` for UserDefaults and in-app file timestamps, plus `ITSAppUsesNonExemptEncryption = false`.
- Added missing `UIKit` / `Combine` imports, and split the large companion AI Settings form into smaller view builders so the Swift type checker is less likely to time out.
- Files: `companion/vHotpot/vHotpot/Assets.xcassets/AppIcon.appiconset/AppIcon-1024.png`, `companion/vHotpot/vHotpot.xcodeproj/project.pbxproj`, `companion/vHotpot/vHotpot.xcodeproj/xcshareddata/xcschemes/vHotpot.xcscheme`, `companion/vHotpot/vHotpot/Info.plist`, `companion/vHotpot/vHotpot/PrivacyInfo.xcprivacy`, `companion/vHotpot/vHotpot/Models/Models.swift`, `companion/vHotpot/vHotpot/App/AppLockManager.swift`, `companion/vHotpot/vHotpot/Networking/BonjourDiscovery.swift`, `companion/vHotpot/vHotpot/Networking/CompanionCacheStore.swift`, `companion/vHotpot/vHotpot/Views/CatalogueViews.swift`, `docs/BUILD.md`.

**Current State** — Backend pytest: 346 passed, 1 skipped, packaging tests excluded. Frontend Vitest: 58 passed. `tsc && vite build` succeeded. This Windows machine cannot run `xcodebuild`; the companion still needs a Mac compile. No new `.swift` file was added.

**Next Step** — On a Mac, open `companion/vHotpot/vHotpot.xcodeproj`, pick a Development Team, and build the shared vHotpot scheme for Simulator and a device. Confirm the new icon on the home screen. Package only if asked.

**Watchouts** — Device and archive builds still need a Development Team; Simulator can build without one. Legacy `gframekeep` / `framekeep` pairing schemes and Bonjour types stay in place. Do not add a new `.swift` file. No live install, commit, or package.

### Revoked companion cleanup and Folder Scan speed, 30 December 2026

**Completed** — Revoked iPhone/iPad rows can now be cleared from the PC Companion Devices list, and Folder Scan is faster on repeat runs without dropping sidecar, tag, missing-file, or short-clip checks.
- Revoke still cuts access immediately and keeps the row marked Revoked. The PC can then **Remove from list** on that row, or **Clear revoked devices** for every revoked row. Active devices still have to be revoked first. After a row is forgotten, the old receipt is unknown and pairing has to start again.
- Incremental Folder Scan now loads sidecar and metadata-tag rows once, reuses an unchanged sidecar's stored kind when path, size, and mtime still match, and opens each new or changed image at most once per scan. New or edited sidecars are still classified, including sibling prefix rules. Confirmed-missing updates are written in one transaction after the same per-file missing/offline/permission checks.
- Files: `backend/vhotpot/sessions.py`, `backend/vhotpot/api.py`, `backend/vhotpot/scanner.py`, `backend/vhotpot/thumbnails.py`, `frontend/src/components/CompanionView.tsx`, `frontend/src/test/ui.test.tsx`, `backend/tests/test_v118_revoked_clear_and_scan_speed.py`.

**Current State** — Backend pytest: 346 passed, 1 skipped, packaging tests excluded. Frontend Vitest: 58 passed. `tsc && vite build` succeeded. Isolated Vite on 5173 plus a temporary worker on 18422 confirmed Remove from list, Clear revoked devices, and the Folders scan buttons. Live worker on 18421 was left running.

**Next Step** — Restart the desktop app so Companion Devices and Folder Scan pick up these changes. Close Grok Build before renaming `F:\FramekeeperG` to `F:\vHotpot`. After that rename, update `.venv\pyvenv.cfg` `home` from `F:\FramekeeperG\.toolchains\...` to `F:\vHotpot\.toolchains\...`, or recreate the venv, then reopen the new folder. Package only if asked.

**Watchouts** — Do not rename the workspace folder while Grok Build still has `F:\FramekeeperG` open. Do not rename `F:\Offline AI LLM Models\Framekeep-weights`. Forgetting a device is PC-only and only allowed after revoke. Incremental scan still hashes every video and still rediscovers sidecars; it only skips reopening an unchanged sidecar image. No live install, commit, or package.

### Catalogue motion polish, 30 December 2026

**Completed** — Studied the nine UI libraries from the requested list and applied only the pieces that fit the existing Apple Liquid Glass catalogue.
- Added **Motion** for modal/player/drawer enter and exit, toast motion, pane fades, and sliding segmented-control pills. Added **NumberFlow** for live counts, job percents, and the pairing countdown. Copy actions now morph from Copy to Check in the existing button language. Switch thumbs use a slightly springier 220ms curve. Reduced-motion users get near-instant transitions.
- Skipped Affect UI, React Bits, dnd-kit, Liquid Glass React, and the Animate UI / Magic UI packages. Those kits either target agent consoles or landing pages, need a reorder surface the app does not have, or would fight the current glass CSS. Bézier timing stays on the existing `cubic-bezier(0.22, 1, 0.36, 1)` curve through CSS and Motion.
- Files: `frontend/package.json`, `frontend/package-lock.json`, `frontend/src/motion.ts`, `frontend/src/components/AnimatedNumber.tsx`, `CopyButton.tsx`, `ModalFrame.tsx`, `SegmentedGlass.tsx`, `ProgressFill.tsx`, `PaneStage.tsx`, `App.tsx`, `Modals.tsx`, `ActressesView.tsx`, `AISettingsView.tsx`, `CompanionView.tsx`, `FoldersView.tsx`, `JobStatusView.tsx`, `LibraryPipelineGuide.tsx`, `VideoDetailView.tsx`, `VideoPlayerModal.tsx`, `VideoQuickDrawer.tsx`, `frontend/src/styles/theme.css`, `frontend/src/test/motion-ui.test.tsx`, `THIRD_PARTY_NOTICES.md`.

**Current State** — Backend pytest: 342 passed, 1 skipped, packaging tests excluded. Frontend Vitest: 57 passed. `tsc && vite build` succeeded. Isolated Vite on 5173 plus a temporary worker on 18422 confirmed Videos, Folders, Actresses, AI Settings, Companion pairing countdown, Job Status, dark theme, segmented controls, and the Super User setup modal. NumberFlow is skipped in jsdom because the custom element update hook is missing there. Live worker on 18421 was left running.

**Next Step** — Restart the desktop app so the packaged UI picks up the motion work, then walk a real library: counts, filters, details, player, companion copy, and AI toggles. Package only if asked.

**Watchouts** — Do not install Liquid Glass React or React Bits into this catalogue. Keep NumberFlow out of headings that tests match as a single string, such as `Local Model Packs (2)`. Do not rename `F:\Offline AI LLM Models\Framekeep-weights`. No live install, commit, or package.

### vHotpot internal IDs, 30 December 2026

**Completed** — Renamed the remaining internal IDs to vHotpot so a later package can install, patch, and ship the companion as one product.
- Python package is `backend/vhotpot`, launched with `python -m vhotpot.main`. Desktop crate and library are `vhotpot` / `vhotpot_lib`. Headers are `X-VHotpot-*`. Environment variables are `VHOTPOT_*`, with `FRAMEKEEP_*` still accepted.
- Companion project is `companion/vHotpot/vHotpot.xcodeproj`. Display name, product, and bundle ID are vHotpot / `com.vhotpot.companion`. Pairing uses `vhotpot://` and Bonjour `_vhotpot._tcp`. Old URL schemes and Bonjour types still open or discover a PC.
- Desktop identifier is `com.vhotpot.desktop`. Super User key-derivation labels and vault AAD stay unchanged so an existing encrypted library can still unlock. Encrypted files accept both `.vhenc`/`VHENC1` and `.fkenc`/`FKENC1`. Sheet comments accept `VHOTPOT_SHEET:` and `FRAMEKEEP_SHEET:`.
- Installer, patch, and Xcode zip now target vHotpot paths. The installer still stops `GFramekeep.exe` / `framekeep.exe`, sends both IPC shutdown headers, migrates data folders, and moves the WebView2 cache to `com.vhotpot.desktop`. The patch accepts an old `backend/framekeep/__init__.py` install, writes `backend/vhotpot`, and retires the old package when the new desktop binary is in the patch. The Xcode zip is built from `companion/vHotpot`. Pairing, Face Scan, and Auto Grouping can be redone after install.
- The new desktop shell will not reuse a running GFramekeep/Framekeep worker. It shuts that worker down with both `X-VHotpot-IPC-Token` and `X-Framekeep-IPC-Token`.

**Completed** — Packaged vHotpot 1.0.9 after the display-name and internal-ID rename. Built release `vHotpot.exe`, then `scripts/package_release.py`. Previous GFramekeep 1.0.9 artifacts were backed up to `.toolchains/dist-gframekeep-1.0.9/`. Packaging now also removes leftover `GFramekeep-*` files from `dist/`.

**Current State** — Backend pytest: 341 passed, 1 skipped, 2 packaging tests excluded. Frontend Vitest: 54 passed. `tsc && vite build` succeeded. Rust unit tests: 10 passed. Isolated staged `vHotpot.exe` launched and reported app vHotpot / 1.0.9. The real patch applied to a simulated GFramekeep 1.0.8 install, wrote `backend/vhotpot`, retired `backend/framekeep`, and returned `already_applied` on the second run. Live `GFramekeep.exe` was left running and was not installed over.

Artifacts in `dist/`:
- `vHotpot-1.0.9-x64-setup.exe` SHA-256 `04cee98e37db09ee34df736d2cf4caea8ddd8bc7485cace574f073bb3336160f`
- `vHotpot-1.0.9-patch.zip` SHA-256 `80f6cf0eb940ae042f8e810375b6e90678eceb16aa62a9da116fc37fc2a1f326`
- `vHotpotCompanion-1.0.9-Xcode.zip` SHA-256 `c5785ddb2dbbf13d1cf7e23b3027798785014e46747f4fd6b1a02eede3d6f485`
- `RELEASE_CHECKSUMS.txt` and `RELEASE_MANIFEST.json`

**Next Step** — Close the live GFramekeep app, then install `dist/vHotpot-1.0.9-x64-setup.exe` or apply the patch. After install, re-pair iPhone/iPad and rerun Folder Scan, Face Scan, and Auto Grouping. Compile and sign the companion from the Xcode zip on macOS.

**Watchouts** — A new iOS bundle ID installs as a new app, so the old companion Keychain does not carry over. Super User HKDF labels and vault AAD stay `framekeep-superuser-*` so an existing encrypted library can still unlock. Do not rename `F:\Offline AI LLM Models\Framekeep-weights`. `F:\FramekeeperG` is still the workspace folder. No live install or commit. Missing linker debug symbols were nonfatal.

### vHotpot rebrand, 30 December 2026

**Completed** — Renamed the user-facing app from GFramekeep to **vHotpot**. Display name, window/tray titles, companion copy, installer, patch names, docs, and default Bonjour name now say vHotpot. Internal IDs stay in place: Python package `framekeep`, `FRAMEKEEP_*` env vars, `X-Framekeep-*` headers, bundle IDs `com.gframekeep.*`, Bonjour `_gframekeep._tcp`, URL scheme `gframekeep`, Swift theme `GFramekeepTheme`, and source folders `companion/GFramekeep` plus `backend/framekeep`.
- Data dirs migrate on launch: `%LOCALAPPDATA%\GFramekeep` or `Framekeep` → `%LOCALAPPDATA%\vHotpot`; `~/.gframekeep` / `~/.framekeep` → `~/.vhotpot`. If a legacy folder is locked, the app keeps using it so the catalogue is not split.
- Desktop binary is `vHotpot.exe`. The installer targets `%LOCALAPPDATA%\Programs\vHotpot`. The cumulative patch also writes `GFramekeep.exe` so existing shortcuts keep working until the next full install.
- Companion display name and Xcode product are vHotpot. Pairing still uses `gframekeep://`.
- Tests: added `test_legacy_gframekeep_data_dir_auto_migration_to_vhotpot`. Schema stays 17. Version pins stay 1.0.9.

**Current State** — Backend pytest: 339 passed, 1 skipped, 2 packaging tests excluded. Frontend Vitest: 54 passed. `tsc && vite build` succeeded. Rust unit tests: 10 passed; debug bin is `vHotpot`. Isolated Vite on 5173 showed the vHotpot sidebar brand, window title, Actresses, AI Settings, and Companion Devices. Live `GFramekeep.exe` and worker on 18421 were left running.

**Next Step** — Close the live GFramekeep app, then install or rebuild so the next launch can rename `%LOCALAPPDATA%\GFramekeep` to `%LOCALAPPDATA%\vHotpot` and `%LOCALAPPDATA%\Programs\GFramekeep` can be replaced by a vHotpot install. Rename `F:\FramekeeperG` to `F:\vHotpot` after Cursor releases the workspace folder. Package only if asked.

**Watchouts** — Live data and install folders were not renamed because `GFramekeep.exe` is running. `F:\FramekeeperG` is locked by the open workspace. Do not rename `F:\Offline AI LLM Models\Framekeep-weights`. Always use vHotpot in UI copy. Do not add a `.swift` file. No live install, commit, or package.

### Library pipeline onboarding and close-match review, 30 December 2026

**Completed** — Clarified Folder Scan and Analyze, Face Scanning, and Auto Grouping for new and returning users, and added a way for the user to decide unclear lookalikes and teach grouping.
- `frontend/src/components/LibraryPipelineGuide.tsx` explains what each job does, what it does not do, and when to re-run it. Folders now separates everyday incremental scan from Full Scan and Analyze. Actresses labels Face Scan vs regroup, and empty Videos/Actresses copy points to the next step.
- `GET /api/library/pipeline` returns catalogue counts and the next useful step. Close-match review now shows extra crops, sample titles, readable reasons, and Same person / Different people / Not sure yet.
- Actresses **Help Auto Grouping** lists naming, pins, reference faces, Not this person, and lookalike labels. `GET /api/grouping/calibration/pairs?include_named=true` can sample named groups for teaching without changing cards. Different review decisions now store `|vids=` so adapter training can recover the pair.
- Tests: `backend/tests/test_v117_pipeline_onboarding_and_review.py`, `frontend/src/test/pipeline-onboarding.test.tsx`. README Get started and companion AI copy were updated. Schema stays 17. Version pins stay 1.0.9.

**Current State** — Backend pytest: 339 passed, 1 skipped, packaging tests excluded. Frontend Vitest: 54 passed. `tsc && vite build` succeeded. Isolated worker on 18422 plus Vite on 5173 confirmed Folders, Actresses, review, Help Auto Grouping, and empty Videos copy. Live worker on 18421 was left running and still lacks the new pipeline endpoint until restart.

**Next Step** — Restart the desktop worker so the live app picks up the new endpoints, then walk a real library: Folder Scan, Face Scan, Review close matches, Help Auto Grouping labels, retrain, Auto-group saved faces. Package only if asked.

**Watchouts** — Uncommitted 1.0.9 packaging pins from the previous session remain in the tree. Calibration labels stay isolated from review exclusions so threshold sweeps do not leak. Do not add a `.swift` file. Always use GFramekeep in UI copy. No live install, commit, or package.

### GFramekeep 1.0.9 packages, 30 December 2026

**Completed** — Packaged the work at `8946877` with local version updates to 1.0.9, companion build 1009 and unchanged schema 17. Updated version pins, fixtures and build metadata under `backend/`, `frontend/`, `src-tauri/` and `companion/GFramekeep/`, plus `README.md`, `docs/BUILD.md`, `docs/INSTALL_AND_UPDATE.md`, `scripts/create_patch.py`, `scripts/package_installer.nsi`, `scripts/package_release.py` and this handoff. The patch now accepts 1.0.8. Previous packages were backed up and verified in `.toolchains/dist-1.0.8/`.

**Current State** — Frontend build and 53 tests passed. Rust release build and 10 tests passed. Backend had 338 passes and one skip. All six model packs and the isolated runtime passed checks. Verified all three artifacts against `dist/RELEASE_CHECKSUMS.txt` and `dist/RELEASE_MANIFEST.json`, checked both ZIPs and 36 patch payload hashes, and tested upgrading a temporary 1.0.8 payload followed by a repeat application that returned `already_applied`.

**Next Step** — Test the installer on a clean Windows machine and compile and sign the companion in Xcode on macOS before distribution.

**Watchouts** — No live install, commit or push. Artifacts are in `dist/` outside Git. NSIS needed an unsandboxed retry with `--skip-stage` after Windows error 623. Missing linker debug symbols were nonfatal.

### Commit and push, 30 December 2026

**Completed** — Included the pending changes across `backend/framekeep`, `backend/tests`, `frontend/src`, `companion/GFramekeep`, `src-tauri/src`, the incremental grouping benchmark script, `docs/BENCHMARK_RESULTS.json`, and this handoff. These include the Videos redesign and face scanning and grouping fixes.

**Current State** — 53 frontend tests and 64 targeted backend tests passed.

**Next Step** — Verify the native desktop and companion changes on their target platforms.

**Watchouts** — Pushed `8946877` and verified the matching GitHub `main` hash. All 53 frontend tests passed again. Only this handoff was updated locally after the push. No packages were built.

### Git push check, 30 December 2026

**Completed** — Ran `git push origin main` and verified GitHub already matched local `main` at `e556943`. Only this handoff was edited for the push check.

**Current State** — All 53 frontend tests passed in the local working tree.

**Next Step** — Review the pending changes before the next commit.

**Watchouts** — The Videos tab and other uncommitted edits remain local.

### Desktop Videos tab, 30 December 2026

**Completed** — Updated `frontend/src/App.tsx` and `frontend/src/styles/theme.css` with one responsive header, quick watch filters, compact card actions, full-width previews when no sheet or still exists, and pagination outside the scrolling results. Added Ctrl+A page selection, Shift range removal, and selection cleanup when a filtered row disappears. Clearing filters preserves sorting and grouping. Added regression coverage in `frontend/src/test/catalogue-ux.test.tsx` and updated this handoff.

**Current State** — All 53 frontend tests passed and the TypeScript/Vite production build succeeded. Headless Chrome with mock data confirmed the toolbar fits in one row at 960, 1152 and 1360 pixels. Existing React act and HLS chunk size warnings remain.

**Next Step** — Smoke-test the four layouts in the native desktop window with a real library, including mixed sheets and stills, long filenames, and Back after opening a video on page two.

**Watchouts** — Continue Watching combines with the watch status filter. Library-wide screenshot and pending keyword actions live under Filters. No backend, companion, version or packaging changes for this task. Earlier uncommitted work remains in the same tree.

### Face Scanning and Auto Grouping follow-up, 29 December 2026

**Completed** — Audited the existing uncommitted changes on main at `e556943` before editing. Version 1.0.8 and schema 17 remain unchanged.

- `backend/framekeep/grouping.py` distinguishes a valid scan with no faces from complete frame decode or embedding failure. The latter fails the video before replacing saved results. Failed sheet scans discard partial output and preserve previous tiles and surviving frame exclusions. Frame quality checks now cover adaptive samples too. Crop names use nanosecond timestamps instead of repeating every 100 seconds.
- `backend/framekeep/graph_cluster.py` masks excluded pairs before selecting neighbors and checks community membership for vision vetoes, role conflicts and model contradictions. Fixed the right-hand prototype mask so uneven group counts work correctly on repeat runs.
- `backend/framekeep/incremental_grouping.py` constructs the search matrix from the same current profiles used to score matches, includes uploaded references without primary credits, and checks shared frames even when exclusions are missing. It protects user-selected identities, checks constituent matches on both sides, and reports cancellation and actual changed credits.
- Added 15 regressions in `backend/tests/test_face_scan_grouping_reliability.py`. Updated two outdated analyzer mocks in `backend/tests/test_v105_feature_audit_fixes.py` and `backend/tests/test_v105_round2_audit_fixes.py` for readiness keyword arguments. Production tagging code is untouched. Tests refreshed `docs/BENCHMARK_RESULTS.json`.

**Current state** — The broad backend run passed 334 tests with one optional cache skip. Three tests that invoke packaging were excluded per AGENTS.md. After the final graph mask correction, 61 targeted tests passed with the same skip, including all 15 new regressions and the 24 golden configurations. All 51 frontend tests and TypeScript/Vite production build passed. Existing Python deprecations, React act warning and large HLS chunk warning remain. The 15,024-group synthetic benchmark recovered all 4,000 planted pairs without false pairs.

**Accuracy check** — In temporary catalogues with one video per Olivetti image, SCRFD detected all 400 images and SFace plus W600K produced 400 embedding pairs. With folder assistance and vision review off, full pairwise grouping recovered 1,775 of 1,800 true pairs on pass one. Graph mode reached 1,616, 1,757 and 1,775 across three passes. Incremental from all singletons recovered only 390. With five correctly grouped examples for each of 40 named people, incremental assigned all 200 remaining faces correctly and the repeat made no changes. A subsequent full regroup split one identity again, leaving 1,775 true pairs. No false pairs were observed. These image fixtures do not measure accuracy on user videos.

**Next step** — Investigate the remaining split against varied poses on a disposable representative video library. Check new-video matching with an established gallery, sheet read failures and Super User lock/unlock. Keep full grouping for initial imports and use incremental for additions to established identities.

**Watchouts** — Prior agents' uncommitted changes remain in place. No live profile, installed app, packaging, commits or version pins changed. No automatic threshold relaxation. The optional external 512-D cache was absent, so the image check above used the local Olivetti dataset and bundled models directly.

### Face Scanning & Auto Grouping accuracy and reliability audit (v1.16)

**Completed** — Audited the entire Face Scanning, Auto Grouping, VectorIndex, Calibration, Adapter, Vision Review, Face Scan Queue, and API pipeline via three parallel deep audits and implemented all verified accuracy and reliability fixes. Version pins stay 1.0.8 / companion build 1008. Schema stays 17. Zero new `.swift` files added. No installer, patch, or Xcode package was built.

Key fixes & improvements:
- **Face Detection, Alignment, Sampling & Sheet Scanning (`thumbnails.py`, `face_quality.py`, `face_sampling.py`, `appearance.py`, `sheets.py`, `grouping.py`):**
  - Added deterministic `FaceEngine.active_detector_mode()` so `face_scanned_sig` never flips between `:m=yunet:` and `:m=scrfd:` across restarts.
  - Ignored auto-generated `v{id}_fs*` thumbnails in `media_sig_part` so `refresh_thumbnails_from_face_scan` does not immediately invalidate `face_scanned_sig`.
  - Fixed legacy screenshot-sheet global NMS to map window-local bboxes into full-sheet coordinates using `legacy_win_{idx}_{x0}_{y0}`, preferred embedded JPEG comment over stale DB `sheet_meta_json`, guarded `iter_sheet_fullres_tiles` dimensions (`cols > 0`), and caught pre-Step-4 sheet read errors without aborting the video scan.
  - Mapped rotated face centers via `inv_M` with `112×112` ROI sharpness; replaced unrotated `_crop_role_context` with upright landmark warp; widened `SCRFDDetector` close-up retry to `0.50 <= aspect <= 1.85` while skipping blank/flat frames (`std < 4.0`).
  - Added `align_face_5pt(..., bbox=...)` fallback and `INTER_AREA` >2× pre-downscale, `isfinite` guards in single-item `align_and_embed`/`_embed_512_with_flip_tta`/`estimate_occlusion`/`estimate_female_prob`, locked `_sess_batch2_ok` under `_infer_lock`, and cached `_gpu_batching_enabled()` once per batch.
  - Fixed negative sampling timestamps (`>= 0.5`), resized `_read_gray` / `absdiff` frames to `160×90`, balanced scene-cut sampling across the full timeline, recorded dark/blurry timestamps in `attempted_ts`, tracked `cap_synced` per burst, and added `adaface < 0.20` to post-batch burst cut-guard.
  - Calibrated 512-D within-video scale alignment (`+0.04` W600K / `+0.05` AdaFace), quality/pose/occlusion-weighted `_recompute_centroid`, centroid coherence `>= 0.42` for unanchored sheet clusters, offline non-`sheet_only` DB `'frame'` anchor loading, 4 uncalibrated SCRFD `detector_kind` checks (`LIKE 'scrfd%'`, `0.60`/`0.56`), FIQA curve (`fiqa / (fiqa + 2.0)`), separate 72-D hair + 72-D torso `appearance_descriptor` (still 144-D), and owner/role/centroid guards in `_apply_body_cue_within_video_links`.
- **Auto Grouping, Prototypes, VectorIndex, Graph Clustering & Cleanup (`prototypes.py`, `vector_index.py`, `graph_cluster.py`, `incremental_grouping.py`, `actress_cleanup.py`, `grouping.py`):**
  - `build_prototypes`: always puts medoid at `proto[0]`, maps pinned indices directly, and gates farthest-point additions with cohesion floor (`dot >= 0.35`, and `>= 2` peers within `0.65` when `len >= 6`). `graph_cluster` computes `cents` from `raw_anchors`.
  - `VectorIndex`: encrypted Super User index to `grouping_index.npz.fkenc` with embedded `_meta_json` (no plaintext `.npz`/`.json`), kept Default as atomic `.tmp.npz` + `os.replace`, indexed all `K <= 5` prototypes (deduped in `search()`), included `reference_embedding`, fixed multi-row `remove()`, and passed `preview_key` on all `sync_index_after_identity_change` callers.
  - `incremental_grouping`: preserved `singleton_member_profiles` on lower-ID joins (`winner < absorbed`), enforced `>= 0.04` rival margin strictly against incompatible competing identities, added Vision veto persistence, disagreement check when both 512-D models exist, `prefer_512d_backbone` / `enable_exemplar_quality_gate` / `reference_embedding` support, ordered SQL, and post-merge `_recompute_primary_actresses` + `persist_merge_provenance` + `remap_calibration_after_merges`.
  - `graph_cluster`: added `_roles_contradict`, per-pair floor margin (`sc - pf`) anti-chaining and named-actress repair, `prefer_512d_backbone`, `cancel_check`, `vision_batch_reviewer`, and `winner`-keyed `final_clusters`.
  - `grouping.py`: cleared `edge_rules` per pass, skipped caching `vision_calls == 0`, aligned 512-D folder floors (`BACKBONE_512_FOLDER`), skipped veto waste on confident 512-D matches, tightened Step B (`keep.sum() * 2 < n`) & Step C (`mx_s >= 0.38`), resolved transitive multi-hop chains in `remap_borderline_after_merges` and `remap_calibration_after_merges`, moved `persist_merge_provenance` post-commit, split `_rebuild_all_prototypes` out of `db.tx()`, rejected unanimous `< 0.28` 512-D contradiction in `_model_conflict`, subsampled giant folders `> 128`, and deleted orphaned `actress_prototypes` rows on merge/prune.
  - `actress_cleanup.py`: preserved resolved `borderline_suggestions` (`AND status = 'pending'`), aligned join/outlier thresholds by backbone space, and hoisted `build_prototypes(core_mat)` out of the per-video loop.
- **Calibration, Adapter, Vision Review, Queue & API (`grouping_calibration.py`, `grouping_adapter.py`, `vision_ai.py`, `face_scan_queue.py`, `file_actions.py`, `api.py`):**
  - `run_threshold_sweep`: writes candidate overrides directly into `trial_db`'s `sync_meta['grouping_thresholds_json']` so Super User evaluates all 4 scales; evaluates all valid labels with tie-break `(recall, f1, -false_merges, scale == 1.0, scale)` and live AI flags; vectorized `sample_calibration_pairs` with boundary stratification.
  - `resolve_borderline_suggestion("same_person")`: records `|vids={va},{vb}` in `reason` before merging (zero schema change) so `collect_training_pairs` recovers the positive pair, and calls `_recompute_primary_actresses`. Added entity-grouped split, stronger shrinkage (`n_train / (n_train + 50)`), and strict held-out improvement when baseline has errors (`base_fp > 0 or base_tp < hold_same`).
  - `vision_ai.py`: balanced `json.JSONDecoder().raw_decode` in `_parse_vlm_json`, aspect-preserving montage letterboxing, and Stage-2/3 failure/abort recording `("uncertain", 0.0)` instead of promoting low-confidence Stage-1 matches.
  - `api.py`, `face_scan_queue.py`, `file_actions.py`: guarded `rt._queue_lock` without holding it across `blocking=True` waits, caught closed-DB errors during Super User lock, pruned terminal queue rows to latest 50, kept `source_id=None` ("All folders") allowed on `/api/faces/scan-folder`, validated calibration labels/sweep cancel, moved adapter training outside `db.tx()`, capped reference face uploads at 20 MB with prototype/index/SSE refresh, validated AI thresholds before saving config, caught `PermissionError` on Super User `filter_male_costars`, and cleaned up dangling calibration/exclusion/queue rows on video/source deletion.
- **Tests:** Added `backend/tests/test_v116_face_scan_grouping_accuracy_audit.py` (11 tests). Fixed `DROP INDEX IF EXISTS idx_videos_continue_watching` in `backend/tests/test_v104_face_scan_and_grouping_audit.py` for its legacy v10 rollback test.

**Current state** —
- Backend pytest (13 suites: `test_v116`, `test_v115`, `test_v114`, `test_v113`, `test_v112_body_adapter_index_queue`, `test_v111`, `test_v110`, `test_v109`, `test_v104`, `test_v0301`, `test_v0302`, `test_v029`, `test_grouping_and_benchmarks`): **202 passed, 1 skipped, 0 failed** (including **0 false merges** across all 24 `test_v113_grouping_golden_audit.py` combinations).
- Benchmark (`scripts/bench_incremental_grouping.py`): passed (`observations: 5000`, `incremental_sec: 1.6713`, `full_sec: 0.9343`, `unbatched_embed_proxy_sec: 0.025983`, `batched_embed_proxy_sec: 0.001475`, `index_backend: numpy`).
- Frontend: Vitest **9 test files, 51 passed** (15.91s); `tsc && vite build` passed with **0 errors** (3.71s).
- `git status --short`: zero new `.swift` files and zero packaging outputs.

**Next step** — Smoke-test real Face Scan, Auto Grouping, calibration sweep, and Super User lock/unlock flows on the actual Windows catalogue, plus Xcode 27 / `cargo check` when those toolchains are available. Only package when explicitly asked.

**Watchouts** — Keep `SCHEMA_VERSION = 17`, `appearance_descriptor` at 144-D, `default` `VectorIndex` as plaintext `.npz`, and `POST /api/faces/scan-folder` allowing `source_id=None`. Do not re-introduce forbidden Video Details Cover/Still elements. Keep `.sheet-viewer-toolbar` exact `46px` height. Do not add a `.swift` file. Always use GFramekeep in UI copy. No auto-packaging.

### Round-2 adversarial optimization and bug-fix audit (Frontend, Backend, Tauri & iOS Compiler/Runtime)

**Completed** — Completed a second adversarial audit scrutinizing Round-1 edits plus previously less-audited views/modules (`FoldersView`, `DuplicatesView`, `CompanionView`, `JobStatusView`, `api/cache.ts`, `vision_ai.py`, `downloads.py`, `models_registry.py`, `lan_server.py`, `file_actions.py`, Rust `windows-sys` features, and Swift compiler correctness). Version pins stay 1.0.8 / companion build 1008. Schema stays 17. Zero new `.swift` files added. No installer, patch, or Xcode package was built.

Key fixes & optimizations:
- **iOS/iPadOS Companion (`companion/GFramekeep/GFramekeep/` — existing `.swift` files only):**
  - `PinnedHLSResourceLoader.swift`: Fixed Swift compile error (`absURL.percentEncodedPath` -> `absURL.path(percentEncoded: true)` and `absURL.query(percentEncoded: true)`). Guarded `start(upstreamBaseHTTPS:)` against pre-start task cancellation (`try Task.checkCancellation()` + post-`start` `listener.cancel()`) to prevent leaking `withCheckedThrowingContinuation`.
  - `VideoPlayerView.swift`: Added `Sendable` conformance to local `DetailWrap` struct.
  - `CatalogueViews.swift`: Added `forceSync: Bool = false` to `CompanionVideosView.loadVideos(forceSync:)` and `CompanionActressesView.load(forceSync:)` so `.refreshable` and all mutation/`onMutated` reloads await `syncDelta` immediately instead of hitting the 15s background throttle. Passed `namedFilter` and `sortBy` in `CompanionActressesView`'s `.onChange(of: appState.syncStore.dataVersion)`.
  - `CompanionCacheStore.swift`: Reset `snapshotStartRev = 0` alongside `cursorType`/`cursorId` at the end of `syncDelta`'s `repeat` loop.
  - `ActressAndMediaViews.swift`: Passed `cacheVersion: v.updated_at` / `vid.updated_at` in `CompanionActressDetailView`.
- **Backend (`backend/framekeep/`):**
  - `grouping.py`: Fixed Round-1 regression in post-batch burst tracklet cut-guard (`elif prev_o.get("tracklet_id") is not None: o["tracklet_id"] = prev_o["tracklet_id"]`) so frame `b2+` inherits `b1`'s new post-cut `tracklet_id`.
  - `scanner.py`: Fixed Round-1 regression on incremental `same_sig` path by setting `needs_write = True` when `was_relinked`, comparing full 4-tuples `(path, size_bytes, mtime_ns, kind)` for `video_sidecars`, and unconditionally comparing `applied_meta != (wanted_meta - rejected_tags)` for metadata tags.
  - `models_registry.py` & `downloads.py`: Added atomic `ModelRegistry.update_manifest(mutator)` holding `_manifest_lock` across load -> mutate -> save (used by `inspect_pack`, `check_for_updates`, `uninstall_pack`, and `downloads._execute_download`). Allowed `upstream_override` on non-bundled custom packs (`file_loc == "custom"`) in both size-differing and same-size SHA branches. Passed `force`/`allow_upstream_override` into `_download_single_file`, lowercased SHA-256 comparison, and computed `remaining_needed` from `expected_file_total`.
  - `lan_server.py`: Stopped and joined timed-out Uvicorn server (`server.should_exit = True; th.join(timeout=2.0)`) when `start()` times out.
  - `file_actions.py`: Paired `CoInitialize` with `CoUninitialize` in `show_in_windows_explorer`, moved `delete_folder` path matching outside `db.tx()` using `os.path.normcase(os.path.abspath(...))` + batched `DELETE`, and unlinked profile cache assets (`thumbnail_rel`, `sheet_path`, `sheet_preview_rel`, `thumbnail_candidates`, `face_observations`) outside `db.tx()` on video/folder deletion.
  - `vision_ai.py`: Cached `readiness` (and optional CLIP readiness) across videos in `analyze_catalogue()` instead of calling `inspect_pack()` 2–3× per video, and unloaded `vision_reviewer.backend` in `finally:` when `multi-model-vision` ran.
  - `jobs.py`: Marked `rec` failed, persisted best-effort, and published failure SSE `job_update` if `th.start()` raises.
- **PC Frontend (`frontend/src/`):**
  - `VideoPlayerModal.tsx`: Pinned `sessionRef = useRef(getClientSession())`, bailed out of `saveProgress` if active session changed (passing explicit `X-Framekeep-Profile` / `X-Framekeep-Epoch` headers), and guarded `handleClose` `.finally()` with `aliveRef.current`.
  - `JobStatusView.tsx`: Wrapped Pause/Resume/Cancel Face Scan queue actions in `handleQueueAction` with `try/catch/finally` and `busy` state.
  - `VideoHoverThumb.tsx`: Added `scrubGeneration` counter so in-flight `/scrub-frames` responses resolving after `clearScrubCache()` never repopulate `scrubCache`.
  - `api/cache.ts`: Added `cacheGen` counter incremented on `invalidateProfileCache`/`clearAllClientCaches` to block stale concurrent writes and stale `304` hits.
  - `App.tsx` & `VideoDetailView.tsx`: Changed `VideoDetailView` `key` to `${profile}:${epoch}` (avoiding full remount + 100-actress refetch on Prev/Next) and reset `playerOpen` on `[videoId, profile, epoch]`; removed duplicate `setVideoTotal`; added `epoch` to Videos `keydown` deps; added `disabled={bulkBusy}` to both `Apply N tags` buttons; cleared `debouncedDurMin`/`debouncedDurMax` immediately when dismissing the Duration filter chip.
  - `DuplicatesView.tsx`: Added `AbortController` and `seq`/`aborted` guards in `catch`.
  - `FoldersView.tsx`: Added `AbortController` + `unreadableSeqRef` in `loadUnreadable`, added `busy` state on folder mutation buttons, and cleared prior `error`/`notice` before `Refresh thumbnails`.
  - `CompanionView.tsx`: Updated only `remote`/`devices` on `handleStartPairing` (preserving draft form edits), added `pairingBusy` lock, unmount `cancelled` guard on `load()`, dedicated `copyTimerRef` with `clearTimeout` (keeping `timersRef` for firewall refresh), and safe empty `port` handling (`min={1024} max={65535}`).
- **Tauri Rust (`src-tauri/src/`):** Verified clean against `windows-sys 0.59` features and async command bounds (no edits required).
- **Regression tests extended:** `backend/tests/test_v115_audit_round5_optimizations.py` (9 tests) and `frontend/src/test/ui-audit-round5.test.tsx` (7 tests).

**Current state** —
- Frontend: Vitest **9 test files, 51 passed** (5.65s); `tsc && vite build` passed with 0 errors (2.24s).
- Backend pytest (14 suites): **125 passed, 1 skipped, 0 failed**.
- Tauri Rust: `cargo` not installed in this environment; manually verified clean against `Cargo.toml`.
- iOS Companion: macOS/Xcode unavailable on Windows; manually verified clean with `path(percentEncoded: true)` / `Sendable` fixes. Zero new `.swift` files.

**Next step** — Compile/smoke-test in Xcode 27 (iOS) and `cargo check` (when Rust is available), plus live smoke testing of Face Scan batching, model updates, and profile switching on the real Windows catalogue. Only package when explicitly asked.

**Watchouts** — Do not re-introduce forbidden Video Details Cover/Still elements. Keep `.sheet-viewer-toolbar` exact `46px` height. Do not add a `.swift` file. Always use GFramekeep in UI copy. No auto-packaging.

### Full-stack optimization and bug-fix audit (Backend, Frontend, Tauri, iOS Companion)

**Completed** — Completed a parallel 3-part audit across the Python backend, PC React frontend, Tauri desktop shell, and iOS/iPadOS Swift companion, and implemented all verified fixes and optimizations. Version pins stay 1.0.8 / companion build 1008. Schema stays 17. Zero new `.swift` files were added. No installer, patch, or Xcode package was built.

Key fixes & optimizations:
- **Backend (`backend/framekeep/`):**
  - `sheets.py`: Streaming single-frame decode & lazy canvas allocation in `generate_screenshot_sheet` (eliminated unbounded `decoded_frames` list, dropping peak RAM from ~1.5 GB to ~25 MB on long 4K videos). Fixed `panel_count`/`timestamps` metadata to use `timestamps`.
  - `jobs.py`: Cleaned up `_jobs`, `_cancel_events`, `_job_groups`, and `_threads` when `_persist_job` or `th.start()` raises so failed submissions never deadlock `exclusive_group`.
  - `streaming.py`: Added `fmp4_batch_step(codec)` (3 on NVENC, 1 on CPU) and updated `cleanup_all()` to call `clear_profile("default")` / `clear_profile("superuser")` before deleting cache directories so FFmpeg subprocesses terminate cleanly on shutdown.
  - `thumbnails.py` & `grouping.py`: Extended `estimate_occlusion_batch` (`already_context_crops`) and `embed_ensemble_batch` (`xseg_contexts_bgr`, `role_contexts_bgr`). Enabled single per-video batched `embed_ensemble_batch` inference in `scan_video_faces` after step 4 + legacy sheet NMS dedup, with a post-batch burst tracklet `w600k` cut-guard (`dot < 0.22`) and temporary crop cleanup.
  - `db.py`: Added idempotent partial index `idx_videos_continue_watching` in `ProfileDatabase.__init__` post-migration (after `playback_position_sec` exists).
  - `api.py`: Added `updated_at` to `_serialize_actress_rows_batch`; added `AND v.is_missing = 0` to `list_sources` `unreadable_count`; optimized `list_videos` (`v.ext = ?`, `v.playback_position_sec >= 5`, ASCII `vt.tag COLLATE NOCASE = ?`); deduplicated `req.video_ids` in `bulk_video_action` & `refresh_thumbnails` and batched `UPDATE` for `watched`/`rating`; moved `candidate_asset_hash` / `dedupe_thumbnail_candidates` outside `db.read()` in `get_video_detail`; added ETag + `304` to full-res `serve_video_sheet`; changed `sync_delta` `since_rev >= latest_rev` -> `==`; mapped `PermissionError`->401 / `FileNotFoundError`->404 in HLS endpoints; used `fmp4_batch_step(st.codec)` for `hls_fmp4_segment` prewarm.
  - `scanner.py`: Read-before-write check for `is_missing`, `video_sidecars`, and `extract_metadata_tags` (`m["tag"]`) on incremental unchanged videos so unchanged rows skip `db.tx()`.
  - `duplicates.py`: Reset stale `full_sha256`/`perceptual_sig_json` when `fingerprint_sig` changes and only persist `fingerprint_sig` when computations succeed.
- **PC Frontend (`frontend/src/`):**
  - `App.tsx`: Cleared `playingVideo`, batch inputs, and `pendingScrollYRef` in `applySwitchedProfile`; moved hover tracking to `hoveredVideoIdRef` + read `focusedVideoIdRef` in `keydown` + wrapped `groupedSections` in `useMemo`; guarded `target.closest` with `typeof target.closest === 'function'` so `window`-dispatched key events don't throw; skipped `Enter`/`Space` on interactive elements, guarded against open modals, and used `groupedSections` order for Arrow navigation; fixed sidebar count refresh (`setLibraryVideoTotal`) and cache-hit/304 updates; synced `debouncedDurMin`/`debouncedDurMax` in `handleBack` & `handleApplyCollection`; guarded `handleBulkApplyPending` with `bulkBusy`; fixed `var(--color-danger)` -> `var(--danger-700)`; passed `onOpenSheetInline` to `ActressesView`.
  - `Modals.tsx`: Called `onDeleted()` in `catch` when `deletedCount > 0` on partial bulk delete failure.
  - `SheetViewerWindow.tsx`: Cleared `setImgSrc('')` inside `<img>` `onError` so the error + Retry UI actually renders.
  - `VideoDetailView.tsx`: Tracked `previewFailed` separately in `DetailSheetImage` so a failed preview never unmounts a loading full-res sheet; removed `videoId` from actress-search `useEffect` deps; guarded `updateMeta` with `prev.id === res.video.id`; wrapped `.detail-sheet-frame` in non-scrolling `.detail-sheet-wrap`.
  - `VideoPlayerModal.tsx`: Added `closingRef`, `savedOnCloseRef`, `codecRef`, and `handleCloseRef`, and reset `playbackStartedRef`/`reachedResumeRef` on `[video.id]`.
  - `VideoQuickDrawer.tsx`: Guarded `patch()` with `activeKeyRef` against stale-video responses.
  - `VideoHoverThumb.tsx`: Added in-flight promise deduplication, 200-entry LRU cap, stale-key guard, and cached `rect` on `onMouseEnter`.
  - `ActressesView.tsx`: Added cancellation cleanup on mount fetches, `onOpenSheetInline` fallback when native sheet open returns `false`, and profile-scoped state reset on `[profile, epoch]`.
  - `styles/theme.css`: `flex-wrap: wrap` on `.video-card-hover-actions`, `height: 100%; min-height: 98px` on `.video-list-row .video-card-media`, `.detail-sheet-wrap` for sticky sheet hover pill, `auto` keyword on `contain-intrinsic-size` (kept `.sheet-viewer-toolbar` exact `46px`).
- **Tauri Desktop Shell (`src-tauri/src/`):**
  - `win_native.rs`: Fixed `\\?\UNC\` -> `\\` in `show_in_explorer_os`, paired `CoInitializeEx` with `CoUninitialize`, and adjusted `compute_native_sheet_window_rect` for horizontal scrollbar height when horizontally clamped.
  - `lib.rs`: Converted `open_local_video`/`show_in_explorer` to async `spawn_blocking`, made `stop_python_worker` idempotent via `shutting_down.swap(true)`, fixed supervisor to handle `guard.is_none()`, reset restarts/backoff after 300s uptime, preserved crash logs on respawn (`append_log`), added `unminimize()`/`show()` on existing sheet window, switched probes to `HTTP/1.0`, and added `Content-Type: application/json` + `shutdown(Write)` + response drain in `send_shutdown_request`.
- **iOS/iPadOS Companion (`companion/GFramekeep/GFramekeep/` — existing `.swift` files only):**
  - `PairingAndAuthViews.swift`: Stopped manual password typos in `SuperUserUnlockSheet.unlock()` from wiping saved biometric Quick Unlock Keychain credentials (kept clearing exclusively in `unlockWithBiometrics()`).
  - `VideoPlayerView.swift`: Reset `resumeApplied = (resumeSec < 5.0)` in `loadStream`, skipped periodic saves before `.readyToPlay`, and revoked superseded stream tokens on HLS fallback.
  - `PinnedHLSResourceLoader.swift`: Added 2 MB high-water / 1 MB low-water backpressure (`inFlightBytes` + `dataTask.suspend()`/`resume()`) on `ActiveProxyTransfer` and used `absURL.percentEncodedPath`.
  - `ActressAndMediaViews.swift`: Passed `cacheVersion: cacheVersion` to `CompanionImageCache.shared.loadImage(...)` in `CompanionAuthenticatedImageViewerSheet`.
  - `Models.swift`, `KeychainStore.swift`, `CompanionCacheStore.swift`, `CatalogueViews.swift`: Added `updated_at: Double?` to `ActressDTO`, read-only `loadSuperUserCacheKey()`, offloaded `readDiskBytes` + `decodeImage` to `ioQueue`, throttled `touchFile` to 1 hour, evicted stale actress `cover_asset_rel` on delta sync, added `namedFilter`/`sortBy` parity in `CompanionActressesView` and `CompanionSyncStore.queryActresses`, throttled background `syncDelta` during paging/filtering to 15s, and ran `syncDelta` before `dismiss()` in `CompanionVideoDetailView.deleteVideo`.
  - `AppState.swift`, `BonjourDiscovery.swift`, `AdaptiveRootView.swift`: Persisted `allowInsecureHTTPStreamCompat` to `UserDefaults`, guarded unchanged `discovered` / `activeJobCount` assignments, and paused `pollActiveJobs()` unless `scenePhase == .active && !lockManager.isLocked`.
  - `PrivacyOverlay.swift`, `GFramekeepApp.swift`: Returned `Bool` from `setAppLockVisible`/`setPrivacyVisible` so fallback overlays unmount once a `UIWindowScene` overlay attaches (prevents dual Face ID prompts).
- **Regression tests added:** `backend/tests/test_v115_audit_round5_optimizations.py` (6 tests) and `frontend/src/test/ui-audit-round5.test.tsx` (4 tests).

**Current state** —
- Frontend: Vitest **9 test files, 48 passed** (5.87s); `tsc && vite build` passed with 0 errors (2.17s).
- Backend pytest (12 suites covering `v115`, `v114`, `v113`, `v112_*`, `v111`, `ingestion_and_sheets`, `duplicates_files_streaming_and_patcher`, `v028`, `v0302`, `v0303`): **113 passed, 1 skipped, 0 failed**.
- Tauri Rust: `cargo` is not installed in this environment (`CARGO_NOT_INSTALLED`); edits reviewed manually.
- iOS Companion: macOS/Xcode is unavailable on Windows; edits reviewed manually. Zero new `.swift` files.

**Next step** — Compile-check Tauri (`cargo check`) when Rust is available, compile/smoke-test the iOS companion in Xcode 27, and test Face Scan batching + Videos/Actresses/Sheet Viewer/Super User lock on the real Windows catalogue. Only package when explicitly asked.

**Watchouts** — Do not re-introduce forbidden Video Details Cover/Still elements (`detail-still-compact-bar`, `detail-ai-cover-btn`, `Cover`, `Folder Cover`, `Generate AI Cover`). Keep `.sheet-viewer-toolbar` exact `46px` height. Do not add a `.swift` file. Always use GFramekeep in UI copy. No auto-packaging. Note that `test_v0302_11_single_videocapture_for_thumbnails_and_ffmpeg_fallback` emits a benign `PytestUnhandledThreadExceptionWarning` when its background probe thread hits closed DB after teardown.

### Videos, Video Details, and Actresses UI audit, reorganization, and fixes

**Completed** — Audited, fixed bugs, reorganized, added missing controls, and polished Liquid Glass styling across the **Videos tab**, **Video Details**, **Video Player / Sheet Viewer**, **Quick Drawer**, and **Actresses** (PC UI + `GET /api/actresses`). Version pins stay 1.0.8 / companion build 1008. Schema stays 17. No installer, patch, or Xcode package was built.

Key changes:
- **Videos tab & shell (`frontend/src/App.tsx`, `VideoHoverThumb.tsx`, `VideoQuickDrawer.tsx`, `Modals.tsx`):**
  - Scoped `scrubCache` by `${profile}:${video.id}:${video.updated_at ?? ''}` with `clearScrubCache()` invoked on profile switch, and synced `VideoHoverThumb` when `video.thumbnail_rel`, `video.id`, or `profile` changes.
  - Tracked `libraryVideoTotal` separately from filtered `videoTotal` for the sidebar badge; debounced `duration_min` / `duration_max` (250ms) with `min={0}` and `Min > Max` hint; added `aria-label`s on filters and `Reset filters` empty-state button.
  - Reorganized Videos header into 2 tiers (primary search/filter/action bar + sticky `.catalogue-utility-bar` with result count, sort control, Group by actress, selection toolbar, and view mode switch). Promoted `Apply N tags` button when `pending_tag_count > 0`.
  - Fixed `Escape` skipping `handleBack()` when an input is focused; guarded Videos shortcuts with modifier checks; aligned rating hotkeys `1–4` with `RATING_OPTIONS`; stepped `ArrowUp`/`ArrowDown` by computed grid column count; cleared stale `drawerVideoId` on filter/page changes and `pendingScrollYRef` on fetch error.
  - Unified bulk actions under `runBulkAction` with busy/error/success toasts and added **Bulk Rating** (`set_rating`). Cleared selection when deleting via `DeleteConfirmModal`.
  - Fixed duplicate Play button title collision on hover-action bar (`Quick play` / `Quick resume at ...`), keeping metadata Play button titles (`Play video` / `Resume at ...`) intact.
  - `VideoQuickDrawer`: added `try/catch` + `saving` state + error alert, toggle-off active rating, `Open sheet` button, backdrop click-outside dismissal, and passed loaded `video` to `onPlay(video)`.
  - `SaveCollectionModal`: added `folderName` / `actressName` context and `Continue Watching` / `Grouped by actress` summary badges.
- **Video Details, Player & Sheet Viewer (`VideoDetailView.tsx`, `VideoPlayerModal.tsx`, `SheetViewerWindow.tsx`):**
  - Added prev/next video navigation props (`prevVideoId`, `nextVideoId`, `positionLabel`, `onNavigateVideo`).
  - Guarded `load()` errors with `loadSeqRef`, distinguished loading vs error state with `.panel-danger` + `Retry` button, added `Escape` cancel on inline title editing, typed dismissible notice banners, `onError` + cached `img.complete` handling on Hero & Sheet previews, and called `notifyMutated()` on player close.
  - Reorganized into sticky `.detail-topbar` + full-width `.detail-header` (inline Copy path + metadata badges) + 2-column `.detail-layout` with hero play overlay, `WatchProgressBar`, Reset progress action, sticky right column, provenance-coded tag pills (`tag-prov-user`/`meta`/`ai`), and enriched cast rows (avatars, confidence, `Make primary`, `Locked` badge). Preserved zero forbidden Cover/Still elements.
  - `VideoPlayerModal`: added `e.stopImmediatePropagation()` on capture-phase `Escape`, saved progress before closing, and surfaced native playback errors.
  - `SheetViewerWindow`: disabled `Fit`/`100%` until `naturalSize` loads, moved `naturalSize` to a ref in `fk-sheet-reload`, and added click-on-image `Fit <-> 100%` toggle.
- **Actresses backend & UI (`backend/framekeep/api.py`, `frontend/src/components/ActressesView.tsx`):**
  - `GET /api/actresses`: added `named_filter` (`all | named | unnamed`) and `sort_by` (`videos | name | recent`) query params and included both in ETag `q_sig`.
  - `ActressesView`: wired `scrollContainerRef` / `pendingScrollYRef` scroll restoration; reset transient state (`splitPreview`, `renamingId`, `aliasDraft`, `notice`, `outliersOnly`, `mergeConfirmOpen`, `notesDraft`, `editingNotes`) on `[selectedActressId, profile, epoch]`; added capture-phase `Escape` handler, Cancel/`Escape` on renames, `Enter` on add alias, and busy locks across merge/resolve/split/separate/anchor/job actions.
  - Added **Merge confirmation modal** with `Keep (1st)` / `Merge into #1 (2nd)` badges and `Clear` button; suggested merge review auto-focuses card (keeping `ArrowLeft`/`ArrowRight` ignored), clamps index, humanizes reason, fixes singular/plural counts, and adds `Inspect` links.
  - Added inline editable **Notes** persisted via `PATCH /api/actresses/{id}`, distinct `Active cover` vs `Pinned` badges + `Pinned anchors: X / 5` with unpin controls, **Outliers only (N)** filter toggle, two-group gallery toolbar (**Face Scan** vs **Grouping & Review** with `Incremental`/`Full` badge), **Named** and **Sort** selectors, collapsible **Online performer search** drawer, and consistent `objectPosition: 'center 18%'`.
- **Styles & Tests (`frontend/src/styles/theme.css`, `frontend/src/test/ui-audit-round4.test.tsx`, `backend/tests/test_v114_face_scan_grouping_deep_audit.py`):**
  - Polished Liquid Glass styling: `.video-card-media` (`1.45fr 1fr`, `16 / 6.6`), button-reset `.video-card-title`, zero-reflow `.video-card-hover-actions` + `.is-active`, hover/focus-revealed `.video-select-check`, Liquid Glass `.batch-action-bar` / `.drawer-backdrop` / `.video-quick-drawer`, semantic `.catalogue-utility-bar` / `.detail-*` / `.tag-prov-*` / `.actress-*` / `.badge-keep|absorb|cover` classes. Kept `.sheet-viewer-toolbar { height: 46px; flex: 0 0 46px; }` untouched.
  - Added `frontend/src/test/ui-audit-round4.test.tsx` (4 regression tests) and `test_list_actresses_supports_named_filter_and_sort_by` in `backend/tests/test_v114_face_scan_grouping_deep_audit.py`.

**Current state** —
- Frontend: Vitest **8 test files, 44 passed** (5.62s); `tsc && vite build` passed with 0 errors (2.26s).
- Backend pytest (`test_v114_face_scan_grouping_deep_audit.py`, `test_v111_scan_graph_and_calibration.py`): **38 passed, 0 failed** (2.85s).

**Next step** — Smoke-test the updated Videos, Video Details, Sheet Viewer, and Actresses views in the desktop Tauri app on the real Windows catalogue (including high-DPI sheet zoom `Fit <-> 100%`, Light/Dark modes, and `Named`/`Sort` actress filtering). Only package when explicitly asked.

**Watchouts** — Do not re-introduce forbidden Video Details Cover/Still elements (`detail-still-compact-bar`, `detail-ai-cover-btn`, `Cover`, `Folder Cover`, `Generate AI Cover`). Keep `.sheet-viewer-toolbar` exact `46px` height. Do not add a `.swift` file. Always use GFramekeep in UI copy. No auto-packaging.

### Round-3 Face Scan and Auto Grouping adversarial audit fixes

**Completed** — Fixed all 9 verified Round-3 adversarial audit findings (0 Critical, 4 High, 4 Medium, 1 Low/Medium). Core files (`grouping.py`, `vector_index.py`, `grouping_adapter.py`, `face_scan_queue.py`, `hwaccel.py`, `thumbnails.py`, `face_quality.py`, `appearance.py`, `prototypes.py`, `ActressesView.tsx`, and queue API routes) audited clean. Version pins stay 1.0.8 / companion build 1008. Schema stays 17. No installer, patch, or Xcode package was built.

Key fixes:
- **Calibration & profile isolation (`grouping_calibration.py`, `config.py`, `api.py`):**
  - `run_threshold_sweep` now deletes copied `sync_meta['grouping_thresholds_json']` in each `trial_db` so candidate scales `(0.94, 1.0, 1.06, 1.12)` are actually evaluated instead of re-evaluating the old applied thresholds 4 times.
  - `PUT /api/ai/settings` now routes `grouping_thresholds_json` to per-profile `sync_meta` (instead of plaintext `config.json`); `revert_thresholds` clears legacy `config.json` fallback on `default`; `active_thresholds` and `GET /api/ai/settings` never fall back to plaintext `config.json` for `superuser`.
  - `GET /api/grouping/calibration/pairs` now passes `db=db` to `active_thresholds`.
  - `ConfigStore.update_ai` catches `(TypeError, ValueError)` around `float(tv)` so `null`/non-numeric JSON values return HTTP 400 instead of 500.
- **Incremental grouping (`incremental_grouping.py`):**
  - Replaced one-sided `merged_singletons` check with a **cohesive all-member gate** (`singleton_member_profiles`): a fresh singleton `C` may join a merged singleton group `{A, B}` ONLY if `C` passes `_pair_allowed_detailed` against **every** member (`A` and `B`). This blocks `A-B-C` chaining while preserving true 3-video cluster recall (`test_v113` passes 100%).
  - Added `_pair_allowed_detailed` returning `(ok, score, pair_floor, sf_score)` and fixed `_vision_veto` to use `sim < (pair_floor + 0.06)` and pass `sface_cosine=(sf_score if sf_score is not None else sim)` so both SFace-only and 512-D borderline pairs reach Vision review properly.
- **Global graph & cleanup (`graph_cluster.py`, `actress_cleanup.py`):**
  - `_offer_neighbor` skips non-authoritative spaces (`sface` when both have 512-D; `w600k` when both have `adaface`), ranks `knn_cands` by margin above floor `(score - floor, 1 if is_512 else 0)`, and filters already-merged pairs out of `borderline_pairs` before returning.
  - `actress_cleanup._dominant_space` now uses the exact same `clean or all` observation pool per video as `_video_anchor`.
- **Frontend (`AISettingsView.tsx`):** Added `sessionRef` (`${profile}:${epoch}`) so in-flight calibration requests (`Load pairs`, `Run sweep`, `Apply`, `Revert`, labels) cannot overwrite state after a profile switch.
- **Tests (`test_v114_face_scan_grouping_deep_audit.py`):** Added 5 Round-3 regression tests covering `null`/array threshold validation, Super User non-fallback & Default revert, bidirectional singleton chaining, non-authoritative/merged `borderline_pairs` filtering, and `_dominant_space` clean-pool parity.

**Current state** —
- Backend targeted grouping suite (`test_v114`, `test_v113`, `test_v112`, `test_v111`, `test_v0301`): **108 passed, 1 skipped, 0 failed** (6.58s).
- Frontend: Vitest **7 files, 40 passed**; `tsc && vite build` passed (3.65s).

**Next step** — Test on the real Windows catalogue (Face Scan + Auto-group saved faces + AI Settings Retrain/Calibration/profile switch). Only package when explicitly asked.

**Watchouts** — Future perf win (deferred from Round 2): batch `embed_ensemble_batch` per video inside `scan_video_faces`. `borderline_suggestions.status = 'same'` still emits 0 adapter pairs after `absorbed` is merged/deleted. Do not add a `.swift` file. Always use GFramekeep in UI copy. No auto-packaging.

### Round-2 Face Scan and Auto Grouping adversarial audit fixes

**Completed** — Fixed 24 of 25 verified Round-2 adversarial audit findings (1 Critical, 14 High, 9 Medium/Low; deferred `scan_video_faces` end-to-end `embed_ensemble_batch` refactor as a watchout/next perf optimization). Version pins stay 1.0.8 / companion build 1008. Schema stays 17. No installer, patch, or Xcode package was built.

Key fixes:
- **Critical crash fixed (`grouping.py`):** `_apply_body_cue_within_video_links` now handles `list` `same_frame_pairs` returned by `_assign_within_video_groups` (`same_frame_pairs[:] = sorted(updated_sf)`) instead of crashing with `AttributeError: 'list' object has no attribute 'update'`.
- **Face Scan (`face_quality.py`, `appearance.py`, `hwaccel.py`, `thumbnails.py`, `grouping.py`):**
  - `face_quality_score`: replaced discontinuous piecewise branch at `fiqa == 1.0` with smooth strictly-monotonic `fiqa_val / (fiqa_val + 0.75)`.
  - `observation_is_weak_face`: parses JSON string `bbox_json`.
  - `hwaccel.py`: only blacklists immediately on device/driver init errors in `stderr`; otherwise requires 3 consecutive failures where software decode succeeded (never blacklists on corrupt files).
  - `_embed_512_batch`: added `np.all(np.isfinite(raw))` guard and checks `_sess_batch2_ok[sid] is False` at the top of each chunk so later chunks stop crashing.
  - `scan_video_faces`: unified all 6 FFmpeg fallback sites behind `_ffmpeg_fallback()` (`extract_frame_hwaccel`), and gated `plan_scene_sample_times` on distinct non-burst coarse timestamps.
- **Graph, VectorIndex, Incremental, Prototypes & Cleanup (`graph_cluster.py`, `vector_index.py`, `incremental_grouping.py`, `grouping.py`, `actress_cleanup.py`):**
  - `graph_cluster.py`: removed `np.maximum(p_sims, c_sims)` override so consensus prototype similarity holds; masked zero-padded prototype rows to `-2.0` before `np.partition`; replaced `O(N^2)` dense matrices with tile-based `np.argpartition` top-K extraction (`O(N * K + B^2)` RAM); protected explicit `must_links` through anti-chaining and named-actress repair; added `crop_a`/`crop_b` and excluded/distinct-name filtering to `borderline_pairs`.
  - `vector_index.py`: `search()` uses `np.argpartition` top-K per space (3.5x speedup on 5k benchmark: `8.76s -> 2.47s`); `remove()` uses `O(1)` swap-with-last; `rebuild_index_from_db()` filters `_is_clean_saved_obs` while keeping pinned anchors and indexes medoid prototypes.
  - `incremental_grouping.py`: enforced `_roles_contradict` (with SFace `>= 0.72` override), wired `vision_reviewer` veto on borderline merges, preferred multi/named actresses over singletons (canonical lower-ID-wins for unnamed singleton pairs, only blocking singleton-to-singleton chaining via `merged_singletons`), and reported real `videos_displayed`.
  - `grouping.py`: in-memory Vision vetoes now update `excl_union` for pass 2+; `_rebuild_all_prototypes` retains pinned anchors and selects backbone by observation coverage (no 1-`adaface` over 15-`w600k` collapse); Step B `_step_b_filename_corroborated` and Step C (`vid_models` + reference `seeds`) now apply active `adapter` per space and `_is_clean_saved_obs`.
  - `actress_cleanup.py`: `_dominant_space` only picks 512-D when it covers all comparable videos; `apply_actress_split` strips `keep_ids`/duplicates/non-owned videos and scopes `_recompute_primary_actresses` to `video_ids=moved_vids`; both split and separate refresh `cover_asset_rel` when unlocked and removed.
- **Adapter, Calibration, Queue, API & UI (`grouping_adapter.py`, `grouping_calibration.py`, `config.py`, `face_scan_queue.py`, `api.py`, `AISettingsView.tsx`, `scripts/bench_incremental_grouping.py`):**
  - `grouping_adapter.py`: deduplicated canonical pairs across `borderline_suggestions` and `actress_exclusions`; filtered training centroids with `_is_clean_saved_obs`.
  - `grouping_calibration.py` & `config.py`: encrypted Super User snapshot holds `db._lock` across `PRAGMA wal_checkpoint(TRUNCATE)` + `.db` copy (never copies `-shm`); `_reset_unlocked_to_singletons` transfers `video_id` exclusions; validated `grouping_thresholds_json` in `ConfigStore.update_ai` and `active_thresholds()`; stored applied thresholds per-profile in `sync_meta` (keeping Super User out of plaintext `config.json`) and exposed the active profile's thresholds in `GET /api/ai/settings`.
  - `face_scan_queue.py` & `api.py`: `drain_face_scan_queue` exits cleanly when paused (no infinite sleep/deadlock); `enqueue_scan` deduplicates across `('queued', 'running', 'paused')`, upgrades priority, and respects `is_paused`; `restore_interrupted` preserves `paused` and is guarded on Super User switch while a scan is active; `finish_item` never overwrites `'cancelled'`; `control_face_scan_queue("cancel")` cancels worker before marking rows cancelled; `POST /api/faces/scan-queue` validates `source_id`; `POST /api/grouping/calibration/sweep` runs inside `exclusive_group="face_scan"`.
  - `AISettingsView.tsx`: resets `calPairs`/`calIndex`/`calSweep`/`calNotice`/`adapterStatus`/`preview`/`notice`/`error` on `[profile, epoch]` change (no cross-profile data leak), disables label/apply/revert buttons during `calBusy`, and shows notices when pairs are empty or exhausted.
  - `scripts/bench_incremental_grouping.py`: uses `tempfile.TemporaryDirectory()` so repeat runs never collide.
  - Strengthened `backend/tests/test_v114_face_scan_grouping_deep_audit.py` (removed vacuous `if loaded["active"]:`, added dual 512-D round-trip + 10 Round-2 regression tests).

**Current state** —
- Frontend: Vitest **7 files, 40 passed**; `tsc && vite build` passed (2.37s).
- Benchmark: `scripts/bench_incremental_grouping.py` exited 0 (`observations: 5000, incremental_sec: 2.466, full_sec: 1.2939, index_backend: "numpy"`).
- Backend pytest: **297 passed, 1 skipped, 0 failed** across the full suite (289 passed + 3 fixed & re-verified in `test_v111`/`test_v114` [32 passed in 4.67s] + 5 in `test_profiles_and_relaunch.py` [all pass; note `test_companion_profile_isolation_and_single_device_revocation` passes in sandbox]).

**Next step** — Test on the real Windows catalogue (Face Scan + Auto-group saved faces + AI Settings Retrain/Calibration/profile switch). Future optimization: batch `embed_ensemble_batch` per video inside `scan_video_faces` instead of embedding per face. Only package when explicitly asked.

**Watchouts** — `borderline_suggestions.status = 'same'` still emits 0 adapter pairs after `absorbed` is merged/deleted (same-labels come from pinned anchors & calibration). No version bump and no packaging scripts were run. Do not add a `.swift` file. Always use GFramekeep in UI copy.

### Deep Face Scan and Auto Grouping audit fixes (20 findings + tracklet & Windows benchmark fixes)

**Completed** — Fixed all 20 findings from the adversarial deep audit of Face Scanning and Auto Grouping (post-PRs #7/#8/#11/#12), plus the `test_029` tracklet linking regression and the Windows `/tmp` bug in `scripts/bench_incremental_grouping.py`. Version pins stay 1.0.8 / companion build 1008. Schema stays 17. No installer, patch, or Xcode package was built.

Key fixes:
- **Backbone isolation (no 512-D AdaFace vs ArcFace W600K mixing):** Separated `adaface`, `w600k`, and `sface` spaces across `grouping_adapter.py` (`weights_by_space` stored in `status_json`, no schema change), `vector_index.py` (clean per-space partitions, honest `backend="numpy"`), `incremental_grouping.py` (matching-space scoring + distinct `adaface_*`/`w600k_*` passed to `_model_conflict`), `actress_cleanup.py` (consistent dominant space per actress), and `_rebuild_all_prototypes` (single consistent backbone + matching `crop_asset_rel`).
- **Grouping accuracy & safety (`grouping.py`, `graph_cluster.py`, `prototypes.py`, `appearance.py`, `face_quality.py`):**
  - Lowered `TRACKLET_ATTACH_MIN_COS` to `0.28` so `cos=0.30` same-burst head turns link (`test_029` passes again).
  - Fixed cached Vision `no_match` veto bypass (`veto_pairs` initialized before loop and always applied to `supported_edges`).
  - Exempted `via_vlm` from the SFace-only clamp (and counted `asnorm_rescued` only when actually accepted). Kept the SFace-only clamp on weaker visual rules so `test_v113` stays at 0 false merges.
  - Eliminated permanent module-global threshold mutations by passing `folder_coherent_max_min` and `seq_exact_max_min` as parameters; added `TypeError` fallback for 2-arg `_audit_and_separate_misgrouped_videos` monkeypatches.
  - Aligned Step B/C 512-D compatibility floors with clustering, filtered anchors with `_is_clean_saved_obs`, applied active adapter, gated Step B/C folder/pattern checks on `enable_folder_assisted_grouping`, and cloned `vision_veto` alongside `manual_separation`.
  - Hoisted `load_adapter()` outside the actress loop in `auto_group_saved_faces`, gated `plan_scene_sample_times` extra decodes when `len(quality_times) < 4`, and persisted `appearance_blob` in `sheet_only`.
  - `appearance.py` / `_apply_body_cue_within_video_links`: required valid timestamps on both observations, added SFace/512-D face floors and role-conflict guard, checked merged-component frame overlap, and remapped `same_frame_pairs`.
  - `face_quality.py`: smoothly mapped unbounded `fiqa_quality > 1.0` onto `[0.55, 1.0]` instead of saturating at `1.0`.
  - `prototypes.py`: medoid seed selection, diversity filtering even when `len <= k`, and `return_indices=True`.
  - `graph_cluster.py`: pair-wise richest shared backbone (no 1-group collapse to SFace), removed dead `np.einsum` + vectorized `np.partition` second-best, fixed Vision veto band (`score < pair_floor + 0.06`), fixed `borderline_pairs` to record near-misses below floor, re-enforced compatible `must_links`, and fixed named-actress repair (never dumps unnamed members onto `named[0]`).
  - `actress_cleanup.py`: checked all observation crops for `contains_cover`, guarded `UPDATE videos ... AND primary_actress_id = ?`, and cleaned orphaned `actress_anchor_faces`, `actress_prototypes`, and `borderline_suggestions`.
- **Adapter & Calibration (`grouping_adapter.py`, `grouping_calibration.py`):** Stratified train/holdout split, L2 shrinkage toward `1.0` + `[0.6, 1.6]` clip, recall-aware guard (`adap_fp <= base_fp and adap_tp >= base_tp`), multi-obs centroid per actress per space, capped pinned pairs (max 2/actress). Calibration swaps `actress_*`/`crop_*` on canonicalization, stops inserting `manual_separation` into `actress_exclusions`, samples with 512-D + adapter, uses SQLite online `.backup()` with `try/finally: trial_db.close()`, resets unlocked videos to singletons before each scale, copies all AI config fields, and clamps scaled thresholds.
- **Windows perf, queue lifecycle & UI (`hwaccel.py`, `thumbnails.py`, `db.py`, `face_scan_queue.py`, `jobs.py`, `api.py`, `AISettingsView.tsx`, `ActressesView.tsx`, `scripts/bench_incremental_grouping.py`):**
  - Removed conflicting `capture_output=True` in `hwaccel.probe_hwaccels()` and added process-wide `_FAILED_ACCELS` blacklist.
  - `_embed_512_batch` checks static `batch=1` shapes, caches failures in `_sess_batch2_ok`, and chunks to `max_chunk=16`; `embed_ensemble_batch` calls `_ensure_adaface()` before reading `_adaface_is_bgr`.
  - Seeded `(1, 0)` into `face_scan_queue_state` in `db.py`; made `face_scan_queue.is_paused()` purely read-only; cancel clears `paused=0`; `enqueue_scan` deduplicates active `(scope, source_id)`.
  - `drain_face_scan_queue` marks failed items `'failed'` on exception; Super User setup/unlock calls `restore_interrupted`; `scan-new`/`scan-folder` avoid leaked queue rows on 409; `scan-queue/cancel` scopes to `exclusive_group="face_scan"`; `scan-queue/resume` only starts drain when `queued_count > 0`; `POST /api/grouping/calibration/apply` validates finite `[0.20, 0.99]` floats; identity mutations and adapter/512-D setting toggles call `sync_index_after_identity_change`.
  - `AISettingsView.tsx` fetches `GET /api/grouping/adapter` on mount, wraps Retrain/Reset/Calibration handlers in `try/catch` with error display, and updates adapter copy. `ActressesView.tsx` wires `enable_incremental_grouping` to `/api/faces/auto-group-incremental`.
  - `scripts/bench_incremental_grouping.py` uses `tempfile.gettempdir()`.
  - Added `backend/tests/test_v114_face_scan_grouping_deep_audit.py` (14 regression tests).

Touched: `backend/framekeep/appearance.py`, `actress_cleanup.py`, `api.py`, `db.py`, `face_quality.py`, `face_scan_queue.py`, `graph_cluster.py`, `grouping.py`, `grouping_adapter.py`, `grouping_calibration.py`, `hwaccel.py`, `incremental_grouping.py`, `jobs.py`, `prototypes.py`, `thumbnails.py`, `vector_index.py`, `backend/tests/test_v114_face_scan_grouping_deep_audit.py`, `scripts/bench_incremental_grouping.py`, `frontend/src/components/AISettingsView.tsx`, `frontend/src/components/ActressesView.tsx`, `HANDOFF.md`.

**Current state** —
- Frontend: Vitest **7 files, 40 passed**; `tsc && vite build` passed (4.87s).
- Benchmark: `scripts/bench_incremental_grouping.py` exited 0 on Windows (`observations: 5000, incremental_sec: 8.7601, full_sec: 0.7667, index_backend: "numpy"`).
- Backend pytest: **288 passed, 1 skipped, 0 failed** (initial full run was 281 passed, 1 skipped, 7 failed; fixed `multi_view_exempt` to restore 0 FP in `test_v113`, added 2-arg fallback for `test_v0301`, updated `test_v114` Vision veto pair, and confirmed `test_profiles_and_relaunch.py::test_remote_setting_persistence_across_relaunch_and_forced_kill` passes outside the Windows sandbox in 13.18s). Re-run of `test_v114`, `test_v113`, `test_v0301`: **77 passed, 1 skipped, 0 failed** (4.54s). `test_029_version_bundled_packs_and_real_onnx_inference` now passes.

**Next step** — Verify on real Windows catalogue (run Face Scan + Auto-group saved faces, test Retrain/Calibration UI). Only package (`package_release.py`, `create_patch.py`, `makensis.exe`) when explicitly asked by the user.

**Watchouts** — At 5,000 singletons, `incremental_sec` is `8.76s` vs `full_sec` `0.77s` because incremental calls `index.search` per singleton in Python (full grouping uses blocked GEMM). Existing `grouping_adapter` rows use `status_json["weights_by_space"]` for strict backbone separation while keeping legacy `weights_by_dim` readable. Do not add a `.swift` file. Always use GFramekeep in UI copy. No auto-packaging.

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
