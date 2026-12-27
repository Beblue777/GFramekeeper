"""Windows Explorer file reveal and safe Delete Video / Delete Folder file actions.

Guarantees:
- Show in Windows Explorer opens a new Explorer window selecting the target file,
  handling spaces, Unicode characters, and extended long paths (>260 chars).
- Delete video & Delete folder:
    * Use exact 'Delete' terminology in responses/metadata.
    * Distinguish removing a catalogue entry vs deleting original files from the PC.
    * Prefer recoverable Windows Recycle Bin deletion via Win32 SHFileOperationW (FOF_ALLOWUNDO).
    * Require explicit confirmation for folder deletion or permanent deletion.
    * Protect Windows system directories, Program Files, drive roots, user roots, and Framekeep app/data dirs.
    * Revalidate target path and file identity (size + mtime_ns) immediately before filesystem deletion.
    * Handle files in use, access denied, and unavailable/offline drives cleanly.
    * Report success ONLY after the filesystem operation actually succeeds, then update DB cleanly.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from .config import ConfigStore
from .db import ProfileDatabase
from .media import check_source_root_availability


def _win_long_path(path: Path) -> str:
    s = str(path.resolve())
    if os.name == "nt" and len(s) >= 248 and not s.startswith("\\\\?\\"):
        if s.startswith("\\\\"):
            return "\\\\?\\UNC\\" + s[2:]
        return "\\\\?\\" + s
    return s


def is_protected_path(target: Path, config_store: ConfigStore) -> Optional[str]:
    """Return a non-None reason string if deleting `target` is forbidden for system/app safety."""
    resolved = target.resolve()
    norm = str(resolved).rstrip("\\/").lower()

    # Drive root (e.g. C:\ or F:\)
    if resolved == resolved.parent:
        return f"Refusing to delete drive root: {resolved}"

    # GFramekeep data directory & app directory
    app_dir = Path(os.environ.get("FRAMEKEEP_APP_DIR", str(Path(__file__).resolve().parents[2]))).resolve()
    for protected_root, label in (
        (config_store.data_dir.resolve(), "GFramekeep data directory"),
        (app_dir, "GFramekeep application directory"),
        (Path.home().resolve(), "Windows user profile root"),
    ):
        p_norm = str(protected_root).rstrip("\\/").lower()
        if norm == p_norm or p_norm.startswith(norm + os.sep):
            return f"Refusing to delete protected {label}: {resolved}"
        # Never allow deleting anything inside GFramekeep's own data/app folder via media Delete action
        if label.startswith("GFramekeep") and norm.startswith(p_norm + os.sep):
            return f"Refusing to delete file inside {label}: {resolved}"

    if os.name == "nt":
        # Full subtree protection for OS / Program Files directories
        sys_subtrees = [
            os.environ.get("SystemRoot", r"C:\Windows"),
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.environ.get("ProgramData", r"C:\ProgramData"),
        ]
        for sr in sys_subtrees:
            if not sr:
                continue
            s_norm = str(Path(sr).resolve()).rstrip("\\/").lower()
            if norm == s_norm or norm.startswith(s_norm + "\\") or s_norm.startswith(norm + "\\"):
                return f"Refusing to delete protected Windows system path: {resolved}"

        # Protect C:\Users root itself (cannot delete C:\Users, while allowing user videos in C:\Users\<name>\Videos\...)
        users_root = str(Path(r"C:\Users").resolve()).rstrip("\\/").lower()
        if norm == users_root or users_root.startswith(norm + "\\"):
            return f"Refusing to delete Windows Users root directory: {resolved}"

    return None


def open_folder_in_windows_explorer(folder_path: str) -> dict[str, Any]:
    """Open a directory in Windows Explorer."""
    target = Path(folder_path)
    if not target.is_dir():
        raise FileNotFoundError(f"Folder not found on PC: {folder_path}")
    resolved = target.resolve()
    if os.name != "nt":
        return {"opened": False, "path": str(resolved), "message": "Explorer opening is Windows-only."}
    subprocess.Popen(["explorer.exe", str(resolved)], shell=False)
    return {"opened": True, "path": str(resolved)}


def show_in_windows_explorer(file_path: str) -> dict[str, Any]:
    """Open a new Windows Explorer window with `file_path` selected.

    Uses Win32 `SHOpenFolderAndSelectItems` (which natively supports Unicode, spaces,
    and extended paths) with fallback to `explorer.exe /n,/select,<path>`.
    """
    target = Path(file_path)
    if not target.exists():
        raise FileNotFoundError(f"File not found on PC: {file_path}")
    resolved = target.resolve()

    if os.name != "nt":
        return {"opened": False, "path": str(resolved), "message": "Explorer selection is Windows-only."}

    # Try Win32 SHOpenFolderAndSelectItems first (handles Unicode, commas, spaces, and long paths cleanly)
    try:
        shell32 = ctypes.windll.shell32
        ole32 = ctypes.windll.ole32
        ole32.CoInitialize(None)
        pidl = ctypes.c_void_p()
        sfgao = wintypes.DWORD()
        # ILCreateFromPathW / SHParseDisplayName handles long & Unicode paths
        hr = shell32.SHParseDisplayName(str(resolved), None, ctypes.byref(pidl), 0, ctypes.byref(sfgao))
        if hr == 0 and pidl.value:
            try:
                hr2 = shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0)
                if hr2 == 0:
                    return {"opened": True, "method": "SHOpenFolderAndSelectItems", "path": str(resolved)}
            finally:
                ole32.CoTaskMemFree(pidl)
    except Exception:
        pass

    # Fallback: explorer.exe /n,/select,"<path>" (opens a new window with the file selected)
    arg_str = f'/n,/select,"{resolved}"'
    subprocess.Popen(f"explorer.exe {arg_str}", shell=False)
    return {"opened": True, "method": "explorer.exe", "path": str(resolved)}


# ---- Win32 Recoverable Deletion (Recycle Bin via SHFileOperationW) ----

class _SHFILEOPSTRUCTW(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("wFunc", wintypes.UINT),
        ("pFrom", wintypes.LPCWSTR),
        ("pTo", wintypes.LPCWSTR),
        ("fFlags", ctypes.c_uint16),
        ("fAnyOperationsAborted", wintypes.BOOL),
        ("hNameMappings", ctypes.c_void_p),
        ("lpszProgressTitle", wintypes.LPCWSTR),
    ]


FO_DELETE = 3
FOF_SILENT = 0x0004
FOF_NOCONFIRMATION = 0x0010
FOF_ALLOWUNDO = 0x0040
FOF_NOERRORUI = 0x0400


def _move_to_recycle_bin_win32(target: Path) -> tuple[bool, Optional[str]]:
    """Move a file or directory to Windows Recycle Bin using SHFileOperationW."""
    if os.name != "nt":
        return False, "Recycle Bin unavailable on non-Windows platform"

    resolved_str = str(target.resolve())
    # SHFileOperationW requires double-null-terminated string
    p_from = resolved_str + "\0\0"
    op = _SHFILEOPSTRUCTW()
    op.hwnd = None
    op.wFunc = FO_DELETE
    op.pFrom = p_from
    op.pTo = None
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI

    rc = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if rc == 0 and not op.fAnyOperationsAborted and not target.exists():
        return True, None
    # Common Win32 error interpretations
    err_map = {
        2: "File or folder not found",
        5: "Access denied",
        32: "File is currently in use by another process",
        120: "Recycle Bin is not supported on this drive or path",
        1223: "Operation cancelled",
    }
    return False, err_map.get(int(rc), f"Recycle Bin deletion failed (Win32 error {rc})")


def _delete_filesystem_target(target: Path, *, permanent: bool) -> dict[str, Any]:
    """Delete a file or folder on disk, preferring recoverable Recycle Bin unless permanent=True."""
    if not target.exists():
        raise FileNotFoundError(f"Target does not exist on PC: {target}")

    if not permanent and os.name == "nt":
        ok, err = _move_to_recycle_bin_win32(target)
        if ok:
            return {"deleted_from_disk": True, "recoverable": True, "method": "recycle_bin"}
        # If Recycle Bin failed because file is in use / access denied -> fail immediately, DO NOT silently permanently delete!
        raise OSError(
            f"Could not move '{target}' to Recycle Bin: {err}. "
            "If this drive does not support Recycle Bin, confirm permanent Delete explicitly."
        )

    # Explicit permanent deletion
    lp = _win_long_path(target)
    if target.is_dir():
        shutil.rmtree(lp)
    else:
        os.unlink(lp)
    if target.exists():
        raise OSError(f"Filesystem verification failed: '{target}' still exists after Delete")
    return {"deleted_from_disk": True, "recoverable": False, "method": "permanent"}


def delete_video(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    video_id: int,
    delete_original_file: bool = False,
    permanent: bool = False,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Delete a video from catalogue only, or Delete the original video file on the PC."""
    with db.read() as conn:
        row = conn.execute(
            "SELECT v.*, s.path AS source_root FROM videos v JOIN sources s ON s.id = v.source_id WHERE v.id = ?",
            (video_id,),
        ).fetchone()
    if not row:
        raise KeyError(f"Video {video_id} not found")
    video = dict(row)
    target = Path(video["path"])

    disk_result = {"deleted_from_disk": False, "recoverable": False, "method": "catalogue_only"}
    if delete_original_file:
        if permanent and not confirmed:
            raise PermissionError("Explicit confirmation is required for permanent Delete.")
        prot = is_protected_path(target, config_store)
        if prot:
            raise PermissionError(prot)

        online, reason = check_source_root_availability(video["source_root"])
        if not online:
            raise OSError(f"Source drive is unavailable ({reason}); cannot Delete file on PC.")
        if not target.is_file():
            raise FileNotFoundError(f"Original file not found on PC: {target}")

        # Revalidate file identity (size + mtime_ns) immediately before deleting!
        st = target.stat()
        if int(st.st_size) != int(video["size_bytes"]) or int(st.st_mtime_ns) != int(video["mtime_ns"]):
            raise RuntimeError(
                f"File identity changed on disk since last scan ({target.name}); rescan before Delete."
            )

        # Perform actual filesystem deletion BEFORE mutating DB!
        disk_result = _delete_filesystem_target(target, permanent=permanent)

    with db.tx() as conn:
        conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))

    return {
        "action": "Delete video",
        "video_id": video_id,
        "pc_path": str(target),
        "scope": "original_file" if delete_original_file else "catalogue_entry",
        "success": True,
        **disk_result,
    }


def delete_folder(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    source_id: Optional[int] = None,
    folder_path: Optional[str] = None,
    delete_original_files: bool = False,
    permanent: bool = False,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Delete a folder (source or subfolder) from catalogue only, or Delete original folder on PC."""
    with db.read() as conn:
        if source_id is not None:
            srow = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
            if not srow:
                raise KeyError(f"Source {source_id} not found")
            target = Path(srow["path"]).resolve()
            source_root = target
        elif folder_path:
            target = Path(folder_path).resolve()
            # Verify folder is inside a registered source folder!
            sources = conn.execute("SELECT * FROM sources").fetchall()
            matched_src = None
            for s in sources:
                sr = Path(s["path"]).resolve()
                if target == sr or str(target).lower().startswith(str(sr).lower().rstrip("\\/") + os.sep):
                    matched_src = s
                    break
            if not matched_src:
                raise PermissionError(f"Folder '{target}' is outside all registered catalogue sources.")
            source_id = int(matched_src["id"]) if target == Path(matched_src["path"]).resolve() else None
            source_root = Path(matched_src["path"]).resolve()
        else:
            raise ValueError("Provide either source_id or folder_path")

    if delete_original_files and not confirmed:
        raise PermissionError("Explicit confirmation is required to Delete a folder on the PC.")

    disk_result = {"deleted_from_disk": False, "recoverable": False, "method": "catalogue_only"}
    if delete_original_files:
        prot = is_protected_path(target, config_store)
        if prot:
            raise PermissionError(prot)
        online, reason = check_source_root_availability(str(source_root))
        if not online:
            raise OSError(f"Drive is unavailable ({reason}); cannot Delete folder on PC.")
        if not target.is_dir():
            raise FileNotFoundError(f"Folder not found on PC: {target}")

        # Perform actual filesystem deletion BEFORE mutating DB!
        disk_result = _delete_filesystem_target(target, permanent=permanent)

    removed_videos = 0
    with db.tx() as conn:
        if source_id is not None and target == source_root:
            removed_videos = int(conn.execute("SELECT COUNT(*) FROM videos WHERE source_id = ?", (source_id,)).fetchone()[0])
            conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))
        else:
            prefix = str(target).rstrip("\\/") + os.sep
            rows = conn.execute("SELECT id, path FROM videos").fetchall()
            to_del = [int(r["id"]) for r in rows if str(Path(r["path"]).resolve()).lower().startswith(prefix.lower())]
            for vid in to_del:
                conn.execute("DELETE FROM videos WHERE id = ?", (vid,))
            removed_videos = len(to_del)

    return {
        "action": "Delete folder",
        "pc_path": str(target),
        "scope": "original_folder" if delete_original_files else "catalogue_entries",
        "removed_videos": removed_videos,
        "success": True,
        **disk_result,
    }
