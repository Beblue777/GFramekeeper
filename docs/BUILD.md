# Building vHotpot 1.0.9 from Source

## 1. Prerequisites & Automated Local Toolchains (Windows x64)

Run each PowerShell block from the repository root. The project uses workspace-local toolchains in `.toolchains/`. If the toolchains, `.venv`, frontend dependencies and bundled assets are already in place, start with section 2.

```powershell
# 1. Bootstrap uv, standalone CPython 3.12, Node.js 22 LTS, Rust + xwin MSVC CRT/SDK, LLVM tools, and NSIS
powershell -ExecutionPolicy Bypass -File scripts\setup_toolchains.ps1

# 2. Create Python .venv and install backend + SQLCipher + OpenCV + ONNX Runtime
powershell -ExecutionPolicy Bypass -File scripts\setup_python_env.ps1

# 3. Restore the six bundled packs from the registry. The fonts are in frontend/public/fonts.
.\.venv\Scripts\python.exe scripts\download_bundled_models.py --skip-fonts

# 4. Stage FFmpeg, FFprobe and llama.cpp for Windows packaging
powershell -ExecutionPolicy Bypass -File scripts\stage_ffmpeg.ps1
.\.venv\Scripts\python.exe scripts\stage_llama_cpp.py

# 5. Install React frontend npm dependencies
powershell -ExecutionPolicy Bypass -File scripts\install_frontend_deps.ps1
```

### Verify bundled models offline

```powershell
.\.venv\Scripts\python.exe scripts\download_bundled_models.py --verify-only
```

This read-only check compares the [manifest](../models_bundled/bundled_manifest.json) and all eight files with the sizes and SHA-256 hashes in the [model registry](../backend/vhotpot/models_registry.py). A missing or mismatched file produces a nonzero exit code. Rerun step 3 to repair it. Omit `--skip-fonts` to request the web fonts as well.

Keep the manifest and `models_bundled/clip-vit-b32/clip-vit-b32-vocab-embeddings.npz` in source control. The vocabulary is generated locally and must match its pinned checksum. If regeneration differs, restore the original NPZ from the matching source revision. Git ignores the downloaded ONNX weights and the two staged Windows runtimes. The runtime scripts select upstream releases, so keep a copy of the original runtimes when reproducing a specific installer.

## 2. Building Components

### React Catalogue UI
```powershell
$env:PATH = "$PWD\.toolchains\node;$env:PATH"
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
```

### Tauri v2 Native Windows Desktop Shell

Build the frontend first. The release executable embeds `frontend/dist/`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_tauri.ps1 -RunTests -Release
# Output: src-tauri\target\release\vHotpot.exe
```

### Backend Tests and Benchmarks

Use the normal Windows user profile and temporary directory. File-action tests protect paths inside the app folder, and the secret store uses Windows DPAPI.

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -v --tb=short
.\.venv\Scripts\python.exe scripts\run_real_olivetti_benchmark.py
```

### Clean-PC Windows x64 Installer, Patch & Companion ZIP

Packaging verifies the model bundle before replacing the staging directory. With `--skip-stage` it checks the staged models and compares their manifest with the patch source. Packaging replaces release files in `dist/` and cleans up older packages. The names below use the 1.0.9 release baseline.

```powershell
.\.venv\Scripts\python.exe scripts\package_release.py
```
Outputs in `dist/`:
- `vHotpot-1.0.9-x64-setup.exe` (self-contained Windows x64 installer)
- `vHotpot-1.0.9-patch.zip` (cumulative update for 0.15.0 through 1.0.8)
- `vHotpotCompanion-1.0.9-Xcode.zip` (universal iPhone/iPad SwiftUI project)
- `RELEASE_CHECKSUMS.txt` and `RELEASE_MANIFEST.json`

## 3. Building the Universal iPhone / iPad Companion (macOS + Xcode)

1. Extract `vHotpotCompanion-1.0.9-Xcode.zip` on a Mac with Xcode. The deployment target is iOS/iPadOS 17.0+.
2. Open `vHotpot/vHotpot.xcodeproj`. The shared **vHotpot** scheme is included.
3. Select the **vHotpot** target → **Signing & Capabilities** → pick your **Development Team** and adjust Bundle Identifier (`com.vhotpot.companion`) if needed. Simulator builds can run without a team; a device or archive build needs one.
4. Select any iPhone, iPad, or Simulator destination and press **Build & Run (⌘R)**.
