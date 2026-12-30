# vHotpot 1.0.9

vHotpot is a local video catalogue for Windows with an optional iPhone and iPad companion. The PC stores the library, generates previews, and runs AI jobs. Paired devices can browse, stream, and share videos over your local network.

**What's new in 1.0.9**

The Videos tab adds quick watch filters, persistent pagination, and page selection with Ctrl+A. Face Scan keeps loose detection, then uses a stricter exemplar quality tier for grouping centroids. Sampling can follow scene changes and co-star windows. ArcFace W600K, and AdaFace IR-101 when Ready, are the primary 512-D backbone, with SFace as fallback. AI Settings can switch Auto Grouping to global graph clustering and run an in-app threshold calibration. A Glint360K / ArcFace R100 flagship pack remains a future option until a reliable offline source and license fit are confirmed.

**What's new in 1.0.8**

Auto Grouping keeps a review queue of borderline pairs, named actresses can pin up to five face anchors, and Face Scan samples more densely around clear frontal windows. The Videos tab adds hover scrubbing, multi-select, keyboard controls, and a quick-view drawer. AI Settings uses a status strip and three tabs. PC playback can fall back from direct play to HLS and Continue Watching keeps saved positions.

**What's new in 1.0.7**

Face Scan snaps Video Details face thumbnails from the frames it already sampled. PC and iOS remember the watch position and resume there the next time that video is played, including after the app restarts.

**What's new in 1.0.6**

Actress Auto Grouping keeps co-stars separate, preserves manual corrections during rescans, and avoids reprocessing unchanged face data. Large groups use less memory.

**What's new in 1.0.5**
Catalogue searches treat `_` and `%` literally, match Unicode names and aliases, and find labels such as `Unidentified #3`. AdaFace IR-101 and StashTag downloads verify the real file SHA-256. Actress Auto Grouping keeps FC2 multipart titles together and no longer splits unnamed folder-matched groups on the next auto-group pass. Folder Scanning keeps the same catalogue entry when a video is renamed or moved, Auto Tagging defaults to CLIP and cleans up stale tags, and AI Settings explains how each feature uses the installed models.

## Get started

1. Follow the [install and update guide](docs/INSTALL_AND_UPDATE.md). vHotpot migrates existing GFramekeep and Framekeep folders and settings on Windows.
2. Open **Folders**, add a video directory, and choose **Scan for new or changed videos**. The Default profile starts without scanning or downloading. FFprobe skips clips under 120 seconds and tracks unreadable files for retry. This step ingests files and previews. It does not detect faces.
3. Use **Full Scan and Analyze** only when you need to rebuild every video and re-run visual tagging. Analyze can also run alone in **AI Settings**. Neither path groups actresses.
4. Open **Actresses** and run **Scan new videos for faces**. Face Scan saves face crops, then Auto Grouping builds actress cards. Re-run **Auto-group saved faces** after you name groups, pin anchors, or correct credits. Use **Review close matches** when two cards look alike but the merge is unclear, and **Help Auto Grouping** to label lookalike pairs.
5. Open **Videos** to search by filename, title, actress, or alias. Combine filters, sort or group results, and save the view as a collection.
6. To browse from another device, enable remote access in **Companion Devices** and pair the iPhone or iPad with the one-time QR code.

## Library tools

- **Profiles.** The Default profile opens without a password. Super User uses Argon2id, a SQLCipher database, and AES-GCM encrypted private previews. Press `Ctrl+Shift+L` to lock Super User.
- **Browsing.** Videos and Actresses support small, medium, large, and list layouts. Track watch status and rate videos as Best, Pretty Good, Decent, or Kinda Bad. Reconnect an offline source when its drive letter changes.
- **Previews.** Use an existing cover, choose a thumbnail, or generate a cover from a scene. Screenshot sheets sample every 90 seconds below 40 minutes and every 120 seconds for longer videos. The Windows viewer switches between Fit and 100% at native pixel size.
- **Grouping.** Face scans combine video frames and screenshot tiles. Version 1.0.4 adds rotated face detection, improves rescans of named and locked groups, and keeps manual separations distinct from same-frame exclusions. Version 1.0.5 keeps FC2 multipart titles together and preserves unnamed folder-matched groups across a second auto-group. Review, rename, and merge groups under Actresses.
- **AI settings.** Bundled models include SCRFD, YuNet, SFace, ArcFace W600K, Face Occluder, a performer role model, and CLIP ViT-B/32. Folder Scanning does not run AI models. Incremental scan relinks a moved or renamed file when one surviving copy uniquely matches size and quick hash. Face Scanning stores embeddings and does not call Vision Review; if no video needed a new scan, grouping is left to Auto-Group. Default tagging uses CLIP, or StashTag plus CLIP for adult acts. The optional 3-step vision pack reviews borderline Auto Grouping pairs. Apply recommended setup turns that review on only when the pack, llama-server runtime, and 10+ GB VRAM are all available. Manage downloads and updates in AI Settings. Online performer lookup through Google Cloud Vision and Wikidata is opt-in.
- **Duplicates.** Review byte-identical files first, then likely re-encodes with quality comparisons. Removing a catalogue entry and deleting the original file are separate actions.

## Architecture

| Component | Source | Role |
| --- | --- | --- |
| Windows desktop | [Tauri v2 and Rust](src-tauri/src/) | Starts and supervises the local worker, handles native windows and tray mode |
| Catalogue interface | [React and TypeScript](frontend/src/) | Search, filters, saved collections, AI controls, background job status |
| Local worker | [Python and FastAPI](backend/vhotpot/) | SQLite and SQLCipher schema 14, media scanning, model inference, LAN API and streaming |
| Companion | [SwiftUI](companion/vHotpot/) | iOS and iPadOS 17+, build 1009, TLS pinning, encrypted local cache, Direct Play and HLS |

## Development

- [Build and test instructions](docs/BUILD.md)
- [Project handoff and verification notes](HANDOFF.md)
- [Third-party licenses and notices](THIRD_PARTY_NOTICES.md)
- [Synthetic and 15,024-group benchmarks](docs/BENCHMARK_RESULTS.json)
- [Olivetti YuNet and SFace benchmarks](docs/OLIVETTI_BENCHMARK_RESULTS.json)
