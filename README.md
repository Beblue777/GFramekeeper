# GFramekeep 1.0.4

GFramekeep is a local video catalogue for Windows with an optional iPhone and iPad companion. The PC stores the library, generates previews, and runs AI jobs. Paired devices can browse, stream, and share videos over your local network.

**Source changes since 1.0.4**  
Catalogue searches now treat `_` and `%` literally, match Unicode names and aliases across case and accent composition, and find videos by labels such as `Unidentified #3`. The desktop shows a Retry button when a search fails and labels cached results if it cannot refresh them. These changes are in the source tree. The existing 1.0.4 installer and patch predate them.

## Get started

1. Follow the [install and update guide](docs/INSTALL_AND_UPDATE.md). GFramekeep migrates existing Framekeep folders and settings on Windows.
2. Open **Folders**, add a video directory, and choose **Scan for new or changed videos**. The Default profile starts without scanning or downloading. FFprobe skips clips under 120 seconds and tracks unreadable files for retry.
3. Open **Videos** to search by filename, title, actress, or alias. Combine filters, sort or group results, and save the view as a collection.
4. To browse from another device, enable remote access in **Companion Devices** and pair the iPhone or iPad with the one-time QR code.

## Library tools

- **Profiles.** The Default profile opens without a password. Super User uses Argon2id, a SQLCipher database, and AES-GCM encrypted private previews. Press `Ctrl+Shift+L` to lock Super User.
- **Browsing.** Videos and Actresses support small, medium, large, and list layouts. Track watch status and rate videos as Best, Pretty Good, Decent, or Kinda Bad. Reconnect an offline source when its drive letter changes.
- **Previews.** Use an existing cover, choose a thumbnail, or generate a cover from a scene. Screenshot sheets sample every 90 seconds below 40 minutes and every 120 seconds for longer videos. The Windows viewer switches between Fit and 100% at native pixel size.
- **Grouping.** Face scans combine video frames and screenshot tiles. Version 1.0.4 adds rotated face detection, improves rescans of named and locked groups, and keeps manual separations distinct from same-frame exclusions. Review, rename, and merge groups under Actresses.
- **AI settings.** Bundled models include SCRFD, YuNet, SFace, ArcFace W600K, Face Occluder, a performer role model, and CLIP ViT-B/32. Optional model packs support additional tagging and vision review. Manage downloads and updates in AI Settings. Online performer lookup through Google Cloud Vision and Wikidata is opt-in.
- **Duplicates.** Review byte-identical files first, then likely re-encodes with quality comparisons. Removing a catalogue entry and deleting the original file are separate actions.

## Architecture

| Component | Source | Role |
| --- | --- | --- |
| Windows desktop | [Tauri v2 and Rust](src-tauri/src/) | Starts and supervises the local worker, handles native windows and tray mode |
| Catalogue interface | [React and TypeScript](frontend/src/) | Search, filters, saved collections, AI controls, background job status |
| Local worker | [Python and FastAPI](backend/framekeep/) | SQLite and SQLCipher schema 11, media scanning, model inference, LAN API and streaming |
| Companion | [SwiftUI](companion/GFramekeep/) | iOS and iPadOS 17+, build 1004, TLS pinning, encrypted local cache, Direct Play and HLS |

## Development

- [Build and test instructions](docs/BUILD.md)
- [Project handoff and verification notes](HANDOFF.md)
- [Third-party licenses and notices](THIRD_PARTY_NOTICES.md)
- [Synthetic and 15,024-group benchmarks](docs/BENCHMARK_RESULTS.json)
- [Olivetti YuNet and SFace benchmarks](docs/OLIVETTI_BENCHMARK_RESULTS.json)
