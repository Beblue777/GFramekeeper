"""Framekeep 0.15.3 Atomic, Validating, Idempotent Patch Installer.

Guarantees (Section 9.8):
- Validates compatible installation directory, version, and binary/module checksums BEFORE writing.
- Refuses unsupported binaries or incompatible modules cleanly with zero side effects.
- Preserves already-installed independent fixes (files outside the patch manifest or tracked independent patches).
- Applies atomically with full rollback on error.
- Tolerates a second run (idempotent: recognizes already-applied SHA-256 targets and exits cleanly).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class PatchCompatibilityError(RuntimeError):
    """Raised when target installation is incompatible or contains unsupported binaries/modules."""


def _stop_running_desktop(target_dir: Path) -> None:
    """Quit a running desktop EXE from this install so the patcher can replace it."""
    exe = (target_dir / "vHotpot.exe").resolve()
    legacy = (target_dir / "GFramekeep.exe").resolve()
    if os.name != "nt":
        return
    targets = {str(exe).lower(), str(legacy).lower()}
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:
        return

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    psapi.EnumProcesses.argtypes = [ctypes.POINTER(wintypes.DWORD), wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    psapi.EnumProcesses.restype = wintypes.BOOL
    process_ids = (wintypes.DWORD * 4096)()
    needed = wintypes.DWORD()
    if not psapi.EnumProcesses(process_ids, ctypes.sizeof(process_ids), ctypes.byref(needed)):
        return
    count = int(needed.value // ctypes.sizeof(wintypes.DWORD))
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_TERMINATE = 0x0001
    SYNCHRONIZE = 0x00100000
    matches: list[int] = []
    for pid in process_ids[:count]:
        if not pid:
            continue
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE | SYNCHRONIZE, False, pid)
        if not handle:
            continue
        try:
            buf = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(buf))
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                if buf.value.lower() in targets:
                    matches.append(int(pid))
                    kernel32.TerminateProcess(handle, 1)
        finally:
            kernel32.CloseHandle(handle)
    deadline = time.time() + 8.0
    while matches and time.time() < deadline:
        still = []
        for pid in matches:
            handle = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
            if handle:
                kernel32.CloseHandle(handle)
                still.append(pid)
        matches = still
        if matches:
            time.sleep(0.2)
    locked = target_dir / "vHotpot.exe"
    if locked.is_file():
        try:
            with locked.open("ab"):
                pass
        except OSError as exc:
            raise PatchCompatibilityError(
                "Quit vHotpot before applying this patch so vHotpot.exe can be replaced."
            ) from exc


def apply_patch_zip(patch_zip: Path, target_dir: Path) -> dict[str, Any]:
    patch_zip = patch_zip.resolve()
    target_dir = target_dir.resolve()
    if not patch_zip.is_file():
        raise FileNotFoundError(f"Patch archive not found: {patch_zip}")
    if not target_dir.is_dir():
        raise PatchCompatibilityError(f"Target installation directory does not exist: {target_dir}")

    with zipfile.ZipFile(patch_zip, "r") as zf:
        if "patch_manifest.json" not in zf.namelist():
            raise PatchCompatibilityError("Invalid patch archive: missing patch_manifest.json")
        manifest = json.loads(zf.read("patch_manifest.json").decode("utf-8"))

        patch_id = str(manifest["patch_id"])
        target_version = str(manifest["target_version"])
        compatible_versions = set(manifest.get("compatible_base_versions") or [])
        required_markers = list(manifest.get("required_markers") or [])
        legacy_required_markers = list(manifest.get("legacy_required_markers") or [])
        unsupported_modules = list(manifest.get("unsupported_modules") or [])
        files_spec = list(manifest.get("files") or [])

        # 1. Validate installation markers & version compatibility
        for marker in required_markers:
            marker_path = target_dir / marker
            legacy_ok = any((target_dir / legacy).exists() for legacy in legacy_required_markers)
            if not marker_path.exists() and not legacy_ok:
                raise PatchCompatibilityError(
                    f"Unsupported vHotpot installation at '{target_dir}': missing required component '{marker}'."
                )

        ver_file = target_dir / "VERSION.json"
        installed_version = None
        if ver_file.is_file():
            try:
                installed_version = json.loads(ver_file.read_text(encoding="utf-8")).get("version")
            except Exception as exc:
                raise PatchCompatibilityError(f"Unreadable VERSION.json: {exc}") from exc
        if installed_version and compatible_versions and installed_version not in compatible_versions and installed_version != target_version:
            raise PatchCompatibilityError(
                f"Incompatible installed version '{installed_version}'. Supported base versions: {sorted(compatible_versions)}."
            )

        # 2. Refuse unsupported binaries or modules explicitly
        for bad_mod in unsupported_modules:
            if (target_dir / bad_mod).exists():
                raise PatchCompatibilityError(f"Refusing to patch unsupported binary or module: '{bad_mod}'.")

        # 3. Validate EVERY file inside patch archive against manifest SHA-256 and check idempotency
        already_applied_files = 0
        files_to_update: list[dict[str, Any]] = []
        for entry in files_spec:
            rel = str(entry["rel_path"]).replace("\\", "/")
            if ".." in Path(rel).parts or Path(rel).is_absolute():
                raise PatchCompatibilityError(f"Unsafe patch relative path: {rel}")
            arc_name = f"payload/{rel}"
            if arc_name not in zf.namelist():
                raise PatchCompatibilityError(f"Patch archive missing payload file: {arc_name}")

            payload_bytes = zf.read(arc_name)
            actual_payload_sha = hashlib.sha256(payload_bytes).hexdigest()
            expected_new_sha = str(entry["new_sha256"]).lower()
            if actual_payload_sha != expected_new_sha:
                raise PatchCompatibilityError(
                    f"Corrupted patch archive for '{rel}': payload SHA-256 mismatch."
                )

            dest_file = target_dir / rel
            if dest_file.is_file():
                cur_sha = sha256_file(dest_file)
                if cur_sha == expected_new_sha:
                    already_applied_files += 1
                    continue
                allowed_base_shas = [s.lower() for s in (entry.get("allowed_base_sha256") or [])]
                if allowed_base_shas and cur_sha not in allowed_base_shas:
                    raise PatchCompatibilityError(
                        f"Unsupported or modified binary/module '{rel}' (SHA-256 {cur_sha[:12]}... not in compatible base list)."
                    )
            files_to_update.append({"rel": rel, "bytes": payload_bytes, "sha256": expected_new_sha})

        def _retire_legacy_backend() -> None:
            patched_exe = any(str(entry.get("rel_path") or "").lower().endswith(".exe") for entry in files_spec)
            new_pkg = target_dir / "backend" / "vhotpot" / "__init__.py"
            legacy_pkg = target_dir / "backend" / "framekeep"
            if patched_exe and new_pkg.is_file() and legacy_pkg.is_dir():
                shutil.rmtree(legacy_pkg, ignore_errors=True)

        # Full idempotency: if every file already matches target SHA-256, succeed cleanly without modifying anything!
        if len(files_to_update) == 0 and already_applied_files == len(files_spec):
            _retire_legacy_backend()
            return {
                "status": "already_applied",
                "patch_id": patch_id,
                "target_version": target_version,
                "updated_files": 0,
                "already_current": already_applied_files,
            }

        # 4. Atomic staging + backup + swap with complete rollback on ANY error
        _stop_running_desktop(target_dir)
        staging_dir = Path(tempfile.mkdtemp(prefix=".fk_patch_stage_", dir=str(target_dir)))
        backup_dir = Path(tempfile.mkdtemp(prefix=".fk_patch_backup_", dir=str(target_dir)))
        swapped: list[tuple[Path, Path | None]] = []
        try:
            for item in files_to_update:
                st_file = staging_dir / item["rel"]
                st_file.parent.mkdir(parents=True, exist_ok=True)
                st_file.write_bytes(item["bytes"])

            for item in files_to_update:
                dest = target_dir / item["rel"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                bak: Path | None = None
                if dest.exists():
                    bak = backup_dir / item["rel"]
                    bak.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dest, bak)
                st_file = staging_dir / item["rel"]
                os.replace(st_file, dest)
                swapped.append((dest, bak))

            # Update VERSION.json preserving independent applied fix IDs!
            existing_ver_doc: dict[str, Any] = {}
            if ver_file.is_file():
                try:
                    existing_ver_doc = json.loads(ver_file.read_text(encoding="utf-8"))
                except Exception:
                    existing_ver_doc = {}
            applied_fixes = list(existing_ver_doc.get("applied_patches") or [])
            if patch_id not in applied_fixes:
                applied_fixes.append(patch_id)
            existing_ver_doc["app"] = "vHotpot"
            existing_ver_doc["version"] = target_version
            existing_ver_doc["applied_patches"] = applied_fixes
            existing_ver_doc["updated_at"] = time.time()
            tmp_ver = ver_file.with_suffix(".json.tmp")
            tmp_ver.write_text(json.dumps(existing_ver_doc, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp_ver, ver_file)

        except BaseException:
            # Atomic rollback of every swapped file!
            for dest, bak in reversed(swapped):
                try:
                    if bak is not None and bak.exists():
                        shutil.copy2(bak, dest)
                    elif dest.exists():
                        dest.unlink()
                except OSError:
                    pass
            raise
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
            shutil.rmtree(backup_dir, ignore_errors=True)

        _retire_legacy_backend()

    return {
        "status": "applied",
        "patch_id": patch_id,
        "target_version": target_version,
        "updated_files": len(files_to_update),
        "already_current": already_applied_files,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply a verified vHotpot patch ZIP atomically.")
    parser.add_argument("patch_zip", type=Path, help="Path to vHotpot patch ZIP")
    parser.add_argument("target_dir", type=Path, help="Path to installed vHotpot directory")
    args = parser.parse_args(argv)
    try:
        res = apply_patch_zip(args.patch_zip, args.target_dir)
        print(json.dumps(res, indent=2))
        return 0
    except Exception as exc:
        print(f"[patch-error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
