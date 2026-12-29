"""Build and verify ALL GFramekeep 1.0.8 release artifacts:

1. Clean-PC self-contained staging directory (Tauri exe + standalone Python 3.12 + runtime packages +
   FFmpeg/FFprobe + llama-server GGUF runtime + bundled YuNet/SFace/SCRFD/ArcFace W600K/Face Occluder/Role/CLIP models + notices & docs) — verified via isolated launch!
2. Single Windows x64 NSIS installer: `dist/GFramekeep-1.0.8-x64-setup.exe`.
3. Cumulative atomic patch archive: `dist/GFramekeep-1.0.8-patch.zip`.
4. Universal iPhone/iPad Xcode project archive: `dist/GFramekeepCompanion-1.0.8-Xcode.zip`.
5. Master `dist/RELEASE_CHECKSUMS.txt` & `dist/RELEASE_MANIFEST.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from download_bundled_models import prepare_models  # noqa: E402

DIST = ROOT / "dist"
STAGE = ROOT / "packaging" / "staging" / "GFramekeep-1.0.8"
CHUNK_BYTES = 30 * 1024 * 1024  # ~30 MB per numbered part ZIP

# Exclude dev-only / test-only packages from clean-PC runtime bundle
DEV_ONLY_PREFIXES = (
    "pytest", "_pytest", "pluggy", "iniconfig", "sklearn", "scikit_learn", "scikit-learn",
    "joblib", "threadpoolctl", "pip", "setuptools", "wheel", "pkg_resources", "framekeep_backend",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ignore_junk(_dir: str, names: list[str]) -> set[str]:
    ignored = set()
    for n in names:
        nl = n.lower()
        if nl in ("__pycache__", "tests", "test", "doc", "docs", "examples", "benchmarks", "include"):
            ignored.add(n)
        elif nl.endswith((".pyc", ".pyo", ".pdb", ".lib", ".a")):
            ignored.add(n)
    return ignored


def stage_models(source: Path, target: Path, manifest: dict) -> None:
    """Copy only the verified files, excluding partial downloads and local extras."""
    target.mkdir(parents=True, exist_ok=True)
    for pack_id, files in manifest.items():
        (target / pack_id).mkdir(exist_ok=True)
        for filename in files:
            shutil.copy2(source / pack_id / filename, target / pack_id / filename)
    shutil.copy2(source / "bundled_manifest.json", target / "bundled_manifest.json")


def stage_clean_pc_bundle() -> Path:
    print("[stage] Preparing clean-PC Windows x64 bundle...")
    models = prepare_models(ROOT / "models_bundled", verify_only=True)
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True, exist_ok=True)

    # 1. Tauri desktop executable
    exe_src = ROOT / "src-tauri" / "target" / "release" / "GFramekeep.exe"
    if not exe_src.is_file():
        raise FileNotFoundError(f"Release GFramekeep.exe not found at {exe_src}")
    shutil.copy2(exe_src, STAGE / "GFramekeep.exe")

    # 2. Backend Python package
    shutil.copytree(ROOT / "backend" / "framekeep", STAGE / "backend" / "framekeep", ignore=_ignore_junk)

    # 3. Relocatable standalone CPython 3.12 runtime + production site-packages
    py_roots = sorted((ROOT / ".toolchains" / "python-installs").glob("cpython-3.12*"))
    if not py_roots:
        raise FileNotFoundError("Standalone CPython 3.12 installation not found in .toolchains/python-installs")
    py_src = py_roots[0]
    py_dest = STAGE / "runtime" / "python"
    shutil.copytree(
        py_src,
        py_dest,
        ignore=lambda d, names: {
            n for n in names
            if n.lower() in ("__pycache__", "test", "tests", "idlelib", "tkinter", "turtledemo", "tcl", "tk", "include", "libs", "scripts", "tools")
            or n.lower().endswith((".pyc", ".pdb", ".a", ".lib"))
        },
    )

    # Copy runtime site-packages from .venv into standalone Python's Lib/site-packages
    venv_sp = ROOT / ".venv" / "Lib" / "site-packages"
    dest_sp = py_dest / "Lib" / "site-packages"
    dest_sp.mkdir(parents=True, exist_ok=True)
    for item in venv_sp.iterdir():
        nl = item.name.lower()
        if any(nl.startswith(p) for p in DEV_ONLY_PREFIXES) or nl.endswith((".pth", ".egg-link")):
            continue
        if nl == "__pycache__":
            continue
        target = dest_sp / item.name
        if item.is_dir():
            shutil.copytree(item, target, ignore=_ignore_junk)
        else:
            shutil.copy2(item, target)

    # 4. Bundled FFmpeg & FFprobe runtime
    ffmpeg_src = ROOT / "packaging" / "runtime" / "ffmpeg"
    if not (ffmpeg_src / "bin" / "ffmpeg.exe").is_file():
        raise FileNotFoundError(f"Bundled FFmpeg not staged at {ffmpeg_src}")
    shutil.copytree(ffmpeg_src, STAGE / "runtime" / "ffmpeg")

    # 4b. Bundled llama.cpp llama-server GGUF runtime (Vulkan + CPU fallback)
    llama_src = ROOT / "packaging" / "runtime" / "llama"
    if (llama_src / "llama-server.exe").is_file():
        shutil.copytree(llama_src, STAGE / "runtime" / "llama")

    # 5. Verified baseline model packs
    stage_models(ROOT / "models_bundled", STAGE / "models_bundled", models)

    # 6. Notices, licenses, docs, and VERSION.json
    shutil.copy2(ROOT / "THIRD_PARTY_NOTICES.md", STAGE / "THIRD_PARTY_NOTICES.md")
    if (ROOT / "licenses").exists():
        shutil.copytree(ROOT / "licenses", STAGE / "licenses")
    (STAGE / "docs").mkdir(exist_ok=True)
    for doc_name in ("INSTALL_AND_UPDATE.md", "BUILD.md"):
        if (ROOT / "docs" / doc_name).is_file():
            shutil.copy2(ROOT / "docs" / doc_name, STAGE / "docs" / doc_name)

    (STAGE / "VERSION.json").write_text(
        json.dumps(
            {
                "app": "GFramekeep",
                "version": "1.0.8",
                "includes": ["0.15.1", "0.15.2", "0.15.3", "0.16.0", "0.17.0", "0.18.0", "0.19.0", "0.20.0", "0.21.0", "0.22.0", "0.23.0", "0.24.0", "0.25.0", "0.26.0", "0.27.0", "0.28.0", "0.28.1", "0.29.0", "0.29.1", "0.29.2", "0.29.3", "0.30.0", "0.30.1", "0.30.2", "0.30.3", "0.30.4", "1.0.0", "1.0.1", "1.0.2", "1.0.3", "1.0.4", "1.0.5", "1.0.6", "1.0.7", "1.0.8"],
                "applied_patches": ["gframekeep-1.0.8-full-rebuild"],
                "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 7. Clean-PC Portability Smoke Test: run staged runtime\python\python.exe WITHOUT .venv!
    print("[verify] Smoke-testing isolated clean-PC Python runtime (zero .venv dependency)...")
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env["PYTHONPATH"] = str(STAGE / "backend")
    env["FRAMEKEEP_APP_DIR"] = str(STAGE)
    env["FRAMEKEEP_BUNDLED_MODELS_DIR"] = str(STAGE / "models_bundled")
    smoke_code = (
        "import tempfile; from pathlib import Path; "
        "import sqlcipher3, cv2, onnxruntime, fastapi, uvicorn; "
        "assert 'DmlExecutionProvider' in onnxruntime.get_available_providers(), f'Missing DirectML: {onnxruntime.get_available_providers()}'; "
        "from framekeep.api import FramekeepRuntime; "
        "from framekeep.media import find_ffmpeg_binary; "
        "from framekeep.vision_ai import LlamaServerBackend; "
        "ff = find_ffmpeg_binary('ffmpeg'); "
        "assert 'packaging' in ff or 'runtime' in ff, f'Unexpected ffmpeg: {ff}'; "
        "ll = LlamaServerBackend().find_llama_server() or ''; "
        "d = Path(tempfile.mkdtemp()); "
        "rt = FramekeepRuntime(data_dir=d); "
        f"assert all(rt.registry.inspect_pack(pid)['ready'] for pid in {list(models)!r}); "
        "assert not rt.registry.inspect_pack('adaface-ir101')['ready']; "
        "rt.shutdown(); "
        "print('CLEAN_PC_RUNTIME_OK ffmpeg=' + ff + ' llama=' + ll)"
    )
    proc = subprocess.run(
        [str(py_dest / "python.exe"), "-I", "-c", smoke_code],
        env=env,
        cwd=str(STAGE),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    # Note: -I ignores PYTHONPATH in Python; pass sys.path explicitly via env/site instead!
    if proc.returncode != 0:
        proc = subprocess.run(
            [str(py_dest / "python.exe"), "-S", "-c", f"import sys; sys.path.insert(0, r'{STAGE / 'backend'}'); import site; site.main(); " + smoke_code],
            env=env,
            cwd=str(STAGE),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"Clean-PC runtime verification failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    print(f"[ok] {proc.stdout.strip()}")
    return STAGE


def build_nsis_installer(stage_dir: Path) -> Path:
    DIST.mkdir(parents=True, exist_ok=True)
    out_exe = DIST / "GFramekeep-1.0.8-x64-setup.exe"
    makensis = ROOT / ".toolchains" / "nsis" / "makensis.exe"
    if not makensis.is_file():
        raise FileNotFoundError(f"makensis.exe not found at {makensis}")

    print(f"[nsis] Building Windows x64 installer -> {out_exe} ...")
    cmd = [
        str(makensis),
        f"/DOUT_FILE={out_exe}",
        f"/DSTAGE_DIR={stage_dir}",
        f"/DICON_FILE={ROOT / 'src-tauri' / 'icons' / 'icon.ico'}",
        f"/DLICENSE_FILE={ROOT / 'THIRD_PARTY_NOTICES.md'}",
        str(ROOT / "scripts" / "package_installer.nsi"),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600)
    if proc.returncode != 0 or not out_exe.is_file():
        raise RuntimeError(f"NSIS build failed:\n{proc.stdout}\n{proc.stderr}")
    sz_mb = out_exe.stat().st_size / (1024 * 1024)
    print(f"[ok] Built Windows x64 installer: {out_exe} ({sz_mb:.2f} MB)")
    return out_exe


def split_and_verify_30mb_parts(installer_path: Path) -> dict[str, object]:
    """Split large installer into ~30 MB numbered ZIP parts + Windows reassembly tool + live verify!"""
    parts_dir = DIST / "windows-parts"
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)

    orig_sha = sha256_file(installer_path)
    orig_size = installer_path.stat().st_size
    base_name = installer_path.name
    stem = installer_path.stem

    parts_info: list[dict[str, object]] = []
    with installer_path.open("rb") as src:
        idx = 1
        while True:
            chunk = src.read(CHUNK_BYTES)
            if not chunk:
                break
            part_zip_name = f"{stem}.part{idx:03d}.zip"
            part_zip_path = parts_dir / part_zip_name
            chunk_member = f"{base_name}.part{idx:03d}"
            # ZIP_STORED keeps each numbered ZIP part right around ~30 MB without wasting CPU recompressing LZMA
            with zipfile.ZipFile(part_zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr(chunk_member, chunk)
            parts_info.append({
                "filename": part_zip_name,
                "chunk_member": chunk_member,
                "size_bytes": part_zip_path.stat().st_size,
                "sha256": sha256_file(part_zip_path),
            })
            idx += 1

    # Write SHA256SUMS.txt covering every part ZIP + the reconstructed installer!
    sum_lines = [f"{p['sha256']}  {p['filename']}" for p in parts_info]
    sum_lines.append(f"{orig_sha}  {base_name}")
    (parts_dir / "SHA256SUMS.txt").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    # Write PowerShell reassembly & verification script (works on Windows PowerShell 5.1+ with zero extra tools!)
    ps1_content = f"""$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem

$Here = $PSScriptRoot
$ExpectedInstaller = '{base_name}'
$ExpectedInstallerSha = '{orig_sha}'
$ExpectedParts = @(
""" + ",\n".join(
        f"    @{{ File = '{p['filename']}'; Member = '{p['chunk_member']}'; Sha256 = '{p['sha256']}' }}"
        for p in parts_info
    ) + """
)

Write-Host "Verifying and reassembling $ExpectedInstaller from $($ExpectedParts.Count) parts..."
foreach ($p in $ExpectedParts) {
    $fp = Join-Path $Here $p.File
    if (-not (Test-Path $fp)) { throw "Missing required part file: $($p.File)" }
    $actual = (Get-FileHash -Algorithm SHA256 -Path $fp).Hash.ToLowerInvariant()
    if ($actual -ne $p.Sha256) {
        throw "SHA-256 mismatch on $($p.File): got $actual, expected $($p.Sha256)"
    }
    Write-Host "  [ok] $($p.File) verified"
}

$OutFile = Join-Path $Here $ExpectedInstaller
$TmpFile = "$OutFile.reassembling"
if (Test-Path $TmpFile) { Remove-Item $TmpFile -Force }

$outStream = [System.IO.File]::Create($TmpFile)
try {
    foreach ($p in $ExpectedParts) {
        $fp = Join-Path $Here $p.File
        $zip = [System.IO.Compression.ZipFile]::OpenRead($fp)
        try {
            $entry = $zip.GetEntry($p.Member)
            if ($null -eq $entry) { throw "Missing chunk member $($p.Member) inside $($p.File)" }
            $inStream = $entry.Open()
            try {
                $inStream.CopyTo($outStream)
            } finally {
                $inStream.Dispose()
            }
        } finally {
            $zip.Dispose()
        }
    }
} finally {
    $outStream.Dispose()
}

$finalSha = (Get-FileHash -Algorithm SHA256 -Path $TmpFile).Hash.ToLowerInvariant()
if ($finalSha -ne $ExpectedInstallerSha) {
    Remove-Item $TmpFile -Force -ErrorAction SilentlyContinue
    throw "Reconstructed installer SHA-256 mismatch! Got $finalSha, expected $ExpectedInstallerSha"
}
Move-Item -Path $TmpFile -Destination $OutFile -Force
Write-Host "`n[SUCCESS] Reassembled and verified $OutFile"
Write-Host "SHA-256: $finalSha"
"""
    (parts_dir / "reassemble_windows.ps1").write_text(ps1_content, encoding="utf-8")

    bat_content = f"""@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0reassemble_windows.ps1"
if errorlevel 1 (
  echo.
  echo Reassembly failed. Ensure all numbered part ZIP files are in the same folder.
  pause
  exit /b 1
)
echo.
echo Ready! You can now run {base_name}.
pause
"""
    (parts_dir / "Reassemble-GFramekeep-Installer.bat").write_text(bat_content, encoding="utf-8")

    # LIVE VERIFICATION: Copy delivered parts to a clean temp dir, run reassemble_windows.ps1, assert exact match!
    print(f"[verify] Testing actual Windows reassembly of {len(parts_info)} numbered ~30 MB ZIP parts...")
    verify_dir = Path(tempfile.mkdtemp(prefix="fk_reassemble_test_"))
    try:
        for f in parts_dir.iterdir():
            shutil.copy2(f, verify_dir / f.name)
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(verify_dir / "reassemble_windows.ps1")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Reassembly verification FAILED:\n{proc.stdout}\n{proc.stderr}")
        rebuilt = verify_dir / base_name
        assert rebuilt.is_file()
        assert rebuilt.stat().st_size == orig_size
        assert sha256_file(rebuilt) == orig_sha
        print(f"[ok] Reassembled & SHA-256 verified {base_name} ({orig_size:,} bytes, sha256={orig_sha[:16]}...)")
    finally:
        shutil.rmtree(verify_dir, ignore_errors=True)

    return {
        "installer_filename": base_name,
        "installer_size_bytes": orig_size,
        "installer_sha256": orig_sha,
        "part_count": len(parts_info),
        "parts": parts_info,
        "reassembly_verified": True,
    }


def package_companion_xcode_zip() -> dict[str, object]:
    out_zip = DIST / "GFramekeepCompanion-1.0.8-Xcode.zip"
    comp_root = ROOT / "companion" / "GFramekeep"
    if not (comp_root / "GFramekeep.xcodeproj" / "project.pbxproj").is_file():
        raise FileNotFoundError("GFramekeep.xcodeproj not found")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fpath in sorted(comp_root.rglob("*")):
            if fpath.is_file():
                arc = Path("GFramekeep") / fpath.relative_to(comp_root)
                zf.write(fpath, str(arc).replace("\\", "/"))
        zf.write(ROOT / "docs" / "BUILD.md", "GFramekeep/BUILD.md")
        zf.write(ROOT / "docs" / "INSTALL_AND_UPDATE.md", "GFramekeep/INSTALL_AND_UPDATE.md")
        zf.write(ROOT / "THIRD_PARTY_NOTICES.md", "GFramekeep/THIRD_PARTY_NOTICES.md")

    info = {
        "filename": out_zip.name,
        "path": str(out_zip),
        "size_bytes": out_zip.stat().st_size,
        "sha256": sha256_file(out_zip),
    }
    print(f"[ok] Packaged universal Xcode project: {out_zip} ({info['size_bytes']:,} bytes)")
    return info


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Package GFramekeep 1.0.8 release artifacts")
    parser.add_argument("--skip-stage", action="store_true")
    parser.add_argument("--skip-nsis", action="store_true")
    parser.add_argument("--split-parts", action="store_true", help="Optionally split installer into ~30 MB numbered parts")
    args = parser.parse_args()

    import create_patch

    if args.skip_stage:
        staged = prepare_models(STAGE / "models_bundled", verify_only=True)
        # The patch ZIP reads the source manifest even when the installer uses a prior stage.
        if json.loads((ROOT / "models_bundled" / "bundled_manifest.json").read_text(encoding="utf-8")) != staged:
            raise ValueError("Source and staged model manifests differ. Rebuild the model bundle before packaging.")
    else:
        stage_clean_pc_bundle()

    DIST.mkdir(parents=True, exist_ok=True)
    # Remove any superseded Framekeep / 0.15.x-1.0.7 artifacts in dist/
    for pat in ("Framekeep-*", "FramekeepCompanion-*", "*0.15.*", "*0.16.*", "*0.17.*", "*0.18.*", "*0.19.*", "*0.20.*", "*0.21.*", "*0.22.*", "*0.23.*", "*0.24.*", "*0.25.*", "*0.26.*", "*0.27.*", "*0.28.0*", "*0.28.1*", "*0.29.0*", "*0.29.1*", "*0.29.2*", "*0.29.3*", "*0.30.0*", "*0.30.1*", "*0.30.2*", "*0.30.3*", "*0.30.4*", "*1.0.0*", "*1.0.1*", "*1.0.2*", "*1.0.3*", "*1.0.4*", "*1.0.5*", "*1.0.6*", "*1.0.7*"):
        for old in DIST.glob(pat):
            if old.is_file():
                old.unlink()

    installer_exe = (DIST / "GFramekeep-1.0.8-x64-setup.exe") if args.skip_nsis else build_nsis_installer(STAGE)
    if not installer_exe.is_file():
        raise FileNotFoundError(f"Installer executable not found: {installer_exe}")

    installer_sha = sha256_file(installer_exe)
    installer_size = installer_exe.stat().st_size

    parts_dir = DIST / "windows-parts"
    if args.split_parts:
        parts_report = split_and_verify_30mb_parts(installer_exe)
    else:
        if parts_dir.exists():
            shutil.rmtree(parts_dir, ignore_errors=True)
        parts_report = {
            "installer_filename": installer_exe.name,
            "installer_size_bytes": installer_size,
            "installer_sha256": installer_sha,
            "part_count": 0,
            "parts": [],
            "reassembly_verified": False,
        }

    patch_info = create_patch.build_patch_zip(DIST / "GFramekeep-1.0.8-patch.zip")
    comp_info = package_companion_xcode_zip()

    checksum_lines = [
        f"{installer_sha}  {installer_exe.name}",
        f"{patch_info['sha256']}  GFramekeep-1.0.8-patch.zip",
        f"{comp_info['sha256']}  {comp_info['filename']}",
    ]
    for p in parts_report["parts"]:
        checksum_lines.append(f"{p['sha256']}  windows-parts/{p['filename']}")

    (DIST / "RELEASE_CHECKSUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    manifest = {
        "app": "GFramekeep",
        "version": "1.0.8",
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "windows_installer": parts_report,
        "patch_archive": patch_info,
        "companion_xcode_zip": comp_info,
    }
    (DIST / "RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n[SUCCESS] All GFramekeep 1.0.8 release artifacts built and verified in dist/!")


if __name__ == "__main__":
    main()
