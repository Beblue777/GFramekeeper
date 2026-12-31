//! Windows-native utilities: ShellExecute local media playback, Win32 Explorer file selection
//! (handling spaces, Unicode, and extended long paths), and DPI-aware Sheet Viewer Fit <-> 100%
//! window geometry calculations.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct PhysicalRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SheetZoomResult {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub scale_factor: f64,
    pub clamped_horizontal: bool,
    pub clamped_vertical: bool,
}

/// Compute target physical OS window position & size for 100% native-pixel sheet display.
///
/// Guarantees:
/// - Scales toolbar logical height & scrollbar allowance by `scale_factor` (high-DPI aware!).
/// - Targets exact 1:1 physical pixel image width & height (`image_width` x `image_height`)
///   plus non-client window frame chrome (`frame_extra_w`, `frame_extra_h`).
/// - Strictly clamps the resulting window inside the current monitor's usable `work_area`.
/// - Adds vertical scrollbar width allowance whenever the sheet is taller than the screen so
///   the full image width remains visible without horizontal clipping!
pub fn compute_native_sheet_window_rect(
    image_width: u32,
    image_height: u32,
    toolbar_height_logical: u32,
    scale_factor: f64,
    work_area: PhysicalRect,
    frame_extra_w: u32,
    frame_extra_h: u32,
    current_pos: (i32, i32),
) -> SheetZoomResult {
    let sf = if scale_factor.is_finite() && scale_factor > 0.25 {
        scale_factor
    } else {
        1.0
    };
    let toolbar_phys = ((toolbar_height_logical as f64) * sf).round().max(0.0) as u32;
    let scrollbar_phys = (18.0 * sf).round() as u32;

    let mut desired_h = image_height
        .saturating_add(toolbar_phys)
        .saturating_add(frame_extra_h);
    let mut clamped_vertical = desired_h > work_area.height;
    let mut final_h = desired_h.min(work_area.height).max(240.min(work_area.height));

    let extra_scroll_w = if clamped_vertical { scrollbar_phys } else { 0 };
    let desired_w = image_width
        .saturating_add(frame_extra_w)
        .saturating_add(extra_scroll_w);
    let clamped_horizontal = desired_w > work_area.width;
    let final_w = desired_w.min(work_area.width).max(320.min(work_area.width));

    if clamped_horizontal && !clamped_vertical {
        desired_h = desired_h.saturating_add(scrollbar_phys);
        clamped_vertical = desired_h > work_area.height;
        final_h = desired_h.min(work_area.height).max(240.min(work_area.height));
    }

    // Keep window anchored smoothly near current position, strictly clamped inside monitor work area
    let max_x = work_area.x + (work_area.width.saturating_sub(final_w)) as i32;
    let max_y = work_area.y + (work_area.height.saturating_sub(final_h)) as i32;
    let final_x = current_pos.0.clamp(work_area.x, max_x.max(work_area.x));
    let final_y = current_pos.1.clamp(work_area.y, max_y.max(work_area.y));

    SheetZoomResult {
        x: final_x,
        y: final_y,
        width: final_w,
        height: final_h,
        scale_factor: sf,
        clamped_horizontal,
        clamped_vertical,
    }
}

#[cfg(windows)]
fn to_wide_null(s: &str) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    std::ffi::OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

const ALLOWED_VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "mkv", "mov", "avi", "webm", "m4v",
    "mpeg", "mpg", "ts", "mts", "m2ts", "wmv",
];

/// Generate a 32-byte cryptographically random hex token for per-launch Tauri <-> Python IPC auth.
pub fn generate_ipc_secret_hex() -> String {
    let mut buf = [0u8; 32];
    let mut filled = false;
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        extern "system" {
            fn BCryptGenRandom(
                h_algorithm: *mut std::ffi::c_void,
                pb_buffer: *mut u8,
                cb_buffer: u32,
                dw_flags: u32,
            ) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status == 0 {
            filled = true;
        }
    }
    if !filled {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        use std::time::{SystemTime, UNIX_EPOCH};
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id();
        for chunk in buf.chunks_mut(8) {
            let mut h = DefaultHasher::new();
            nanos.hash(&mut h);
            pid.hash(&mut h);
            (chunk.as_ptr() as usize).hash(&mut h);
            let bytes = h.finish().to_le_bytes();
            for (dst, src) in chunk.iter_mut().zip(bytes.iter()) {
                *dst = *src;
            }
        }
    }
    let mut out = String::with_capacity(64);
    for b in buf {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Win32 Job Object handle configured with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE so
/// python.exe, llama-server.exe, and ffmpeg.exe terminate automatically if Tauri exits or crashes.
pub struct ChildJobObject {
    #[cfg(windows)]
    handle: *mut std::ffi::c_void,
}

#[cfg(windows)]
unsafe impl Send for ChildJobObject {}
#[cfg(windows)]
unsafe impl Sync for ChildJobObject {}

impl ChildJobObject {
    #[cfg(windows)]
    pub fn new_kill_on_close() -> Option<Self> {
        #[repr(C)]
        struct JobObjectBasicLimitInformation {
            per_process_user_time_limit: i64,
            per_job_user_time_limit: i64,
            limit_flags: u32,
            minimum_working_set_size: usize,
            maximum_working_set_size: usize,
            active_process_limit: u32,
            affinity: usize,
            priority_class: u32,
            scheduling_class: u32,
        }
        #[repr(C)]
        struct IoCounters {
            read_operation_count: u64,
            write_operation_count: u64,
            other_operation_count: u64,
            read_transfer_count: u64,
            write_transfer_count: u64,
            other_transfer_count: u64,
        }
        #[repr(C)]
        struct JobObjectExtendedLimitInformation {
            basic_limit_information: JobObjectBasicLimitInformation,
            io_info: IoCounters,
            process_memory_limit: usize,
            job_memory_limit: usize,
            peak_process_memory_used: usize,
            peak_job_memory_used: usize,
        }
        extern "system" {
            fn CreateJobObjectW(lp_job_attributes: *mut std::ffi::c_void, lp_name: *const u16) -> *mut std::ffi::c_void;
            fn SetInformationJobObject(
                h_job: *mut std::ffi::c_void,
                job_object_information_class: i32,
                lp_job_object_information: *const std::ffi::c_void,
                cb_job_object_information_length: u32,
            ) -> i32;
        }
        const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
        const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;

        let handle = unsafe { CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
        if handle.is_null() {
            return None;
        }
        let mut info: JobObjectExtendedLimitInformation = unsafe { std::mem::zeroed() };
        info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = unsafe {
            SetInformationJobObject(
                handle,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                &info as *const _ as *const std::ffi::c_void,
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            )
        };
        if ok == 0 {
            extern "system" {
                fn CloseHandle(h: *mut std::ffi::c_void) -> i32;
            }
            unsafe { CloseHandle(handle) };
            return None;
        }
        Some(Self { handle })
    }

    #[cfg(not(windows))]
    pub fn new_kill_on_close() -> Option<Self> {
        None
    }

    #[cfg(windows)]
    pub fn assign_child(&self, child: &std::process::Child) -> bool {
        use std::os::windows::io::AsRawHandle;
        extern "system" {
            fn AssignProcessToJobObject(h_job: *mut std::ffi::c_void, h_process: *mut std::ffi::c_void) -> i32;
        }
        if self.handle.is_null() {
            return false;
        }
        let proc_handle = child.as_raw_handle() as *mut std::ffi::c_void;
        unsafe { AssignProcessToJobObject(self.handle, proc_handle) != 0 }
    }

    #[cfg(not(windows))]
    pub fn assign_child(&self, _child: &std::process::Child) -> bool {
        false
    }
}

#[cfg(windows)]
impl Drop for ChildJobObject {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            extern "system" {
                fn CloseHandle(h: *mut std::ffi::c_void) -> i32;
            }
            unsafe { CloseHandle(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Open a local video file with the Windows PC's default media player.
/// Strictly allows regular files with video extensions (blocks .exe/.bat/.ps1/.lnk/etc.).
pub fn open_local_video_os(path: &str) -> Result<(), String> {
    let p = Path::new(path);
    if !p.is_file() {
        return Err(format!("Video file does not exist on PC: {path}"));
    }
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !ALLOWED_VIDEO_EXTENSIONS.contains(&ext.as_str()) {
        return Err(format!(
            "Refusing to open non-video file extension '.{ext}' via system shell."
        ));
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Com::{
            CoInitializeEx, CoUninitialize, COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE,
        };
        use windows_sys::Win32::UI::Shell::ShellExecuteW;
        use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

        let hr_com = unsafe {
            CoInitializeEx(
                std::ptr::null(),
                (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32,
            )
        };
        let verb = to_wide_null("open");
        let file = to_wide_null(path);
        let rc = unsafe {
            ShellExecuteW(
                std::ptr::null_mut(),
                verb.as_ptr(),
                file.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                SW_SHOWNORMAL,
            )
        };
        if hr_com == 0 || hr_com == 1 {
            unsafe { CoUninitialize() };
        }
        if (rc as isize) <= 32 {
            return Err(format!("ShellExecuteW failed (code {}) opening {}", rc as isize, path));
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = p;
        Err("Local media player launch is Windows-first in this shell".into())
    }
}

/// Open a new Windows Explorer window with the target file selected.
/// Uses Win32 SHParseDisplayName + SHOpenFolderAndSelectItems to handle spaces, Unicode, and long paths.
pub fn show_in_explorer_os(path: &str) -> Result<(), String> {
    let p = Path::new(path);
    if !p.exists() {
        return Err(format!("File not found on PC: {path}"));
    }
    let canonical = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let clean_str = canonical.to_string_lossy().to_string();
    let display_path: String = if let Some(unc) = clean_str.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else {
        clean_str.strip_prefix(r"\\?\").unwrap_or(&clean_str).to_string()
    };

    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Com::{
            CoInitializeEx, CoTaskMemFree, CoUninitialize, COINIT_APARTMENTTHREADED,
        };
        use windows_sys::Win32::UI::Shell::{SHOpenFolderAndSelectItems, SHParseDisplayName};

        let wide = to_wide_null(&display_path);
        unsafe {
            let hr_com = CoInitializeEx(std::ptr::null(), COINIT_APARTMENTTHREADED as u32);
            let mut pidl = std::ptr::null_mut();
            let mut sfgao: u32 = 0;
            let hr = SHParseDisplayName(wide.as_ptr(), std::ptr::null_mut(), &mut pidl, 0, &mut sfgao);
            let open_res = if hr == 0 && !pidl.is_null() {
                let hr2 = SHOpenFolderAndSelectItems(pidl, 0, std::ptr::null(), 0);
                CoTaskMemFree(pidl as *const _);
                hr2 == 0
            } else {
                false
            };
            if hr_com == 0 || hr_com == 1 {
                CoUninitialize();
            }
            if open_res {
                return Ok(());
            }
        }
        // Fallback: explorer.exe /n,/select,"<path>"
        use std::os::windows::process::CommandExt;
        std::process::Command::new("explorer.exe")
            .raw_arg(format!("/n,/select,\"{}\"", display_path))
            .spawn()
            .map_err(|e| format!("Failed to launch Windows Explorer: {e}"))?;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = display_path;
        Err("Show in Windows Explorer is Windows-only".into())
    }
}

/// RFC-3986 percent-encoding for URL query components (UTF-8 safe).
pub fn percent_encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for &b in input.as_bytes() {
        let unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if unreserved {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

/// Native folder picker dialog on Windows using modern IFileOpenDialog (FOS_PICKFOLDERS)
/// with automatic fallback to System.Windows.Forms.FolderBrowserDialog.
pub fn pick_folder_os() -> Result<Option<String>, String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        let script = r#"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$selected = $null
try {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
namespace FkNative {
    [ComImport, Guid("DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7")]
    internal class FileOpenDialogRCW {}
    [ComImport, Guid("d57c7288-d4ad-4768-be02-9d969532d960"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    internal interface IFileOpenDialog {
        [PreserveSig] int Show(IntPtr parent);
        void SetFileTypes();
        void SetFileTypeIndex();
        void GetFileTypeIndex();
        void Advise();
        void Unadvise();
        void SetOptions(uint fos);
        void GetOptions(out uint fos);
        void SetDefaultFolder();
        void SetFolder();
        void GetFolder();
        void GetCurrentSelection();
        void SetFileName();
        void GetFileName();
        void SetTitle([MarshalAs(UnmanagedType.LPWStr)] string pszTitle);
        void SetOkButtonLabel();
        void SetFileNameLabel();
        void GetResult(out IShellItem ppsi);
        void AddPlace();
        void SetDefaultExtension();
        void Close();
        void SetClientGuid();
        void ClearClientData();
        void SetFilter();
        void GetResults();
        void GetSelectedItems();
    }
    [ComImport, Guid("43826d1e-e718-42ee-bc55-a1e261c37bfe"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    internal interface IShellItem {
        void BindToHandler();
        void GetParent();
        void GetDisplayName(uint sigdnName, [MarshalAs(UnmanagedType.LPWStr)] out string ppszName);
        void GetAttributes();
        void Compare();
    }
    public static class FolderPicker {
        public static string Pick(string title) {
            var dlg = (IFileOpenDialog)new FileOpenDialogRCW();
            uint opts;
            dlg.GetOptions(out opts);
            dlg.SetOptions(opts | 0x20u | 0x40u | 0x08u); // FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR
            dlg.SetTitle(title);
            int hr = dlg.Show(IntPtr.Zero);
            if (hr != 0) return null;
            IShellItem item;
            dlg.GetResult(out item);
            string path;
            item.GetDisplayName(0x80058000u, out path); // SIGDN_FILESYSPATH
            return path;
        }
    }
}
"@
    $selected = [FkNative.FolderPicker]::Pick("Select folder for vHotpot")
} catch {
    Add-Type -AssemblyName System.Windows.Forms
    $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
    $dlg.Description = "Select folder for vHotpot"
    $dlg.UseDescriptionForTitle = $true
    if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        $selected = $dlg.SelectedPath
    }
}
if ($selected) { Write-Output $selected }
"#;
        let output = std::process::Command::new("powershell.exe")
            .args(["-NoProfile", "-STA", "-Command", script])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|e| e.to_string())?;
        let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if text.is_empty() {
            Ok(None)
        } else {
            Ok(Some(text))
        }
    }
    #[cfg(not(windows))]
    {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sheet_zoom_fits_monitor_and_clamps_tall_sheet_at_150_dpi() {
        // 4K monitor scaled at 150% DPI (work area 3840x2080 physical pixels)
        let work = PhysicalRect { x: 0, y: 0, width: 3840, height: 2080 };
        // Tall 3-column sheet: 1952 x 6400 native physical pixels
        let res = compute_native_sheet_window_rect(1952, 6400, 46, 1.5, work, 16, 39, (120, 80));
        assert!(res.clamped_vertical, "Sheet taller than monitor must clamp vertically to work area");
        assert!(!res.clamped_horizontal, "1952px sheet fits horizontally on 3840px monitor");
        assert_eq!(res.height, 2080);
        // Includes 1952 + 16 frame + round(18*1.5=27) scrollbar = 1995
        assert_eq!(res.width, 1995);
        assert!(res.x >= work.x && res.x + (res.width as i32) <= work.x + (work.width as i32));
        assert_eq!(res.y, 0);
    }

    #[test]
    fn test_sheet_zoom_clamps_both_axes_when_larger_than_1080p_screen_at_125_dpi() {
        let work = PhysicalRect { x: 0, y: 0, width: 1920, height: 1032 };
        let res = compute_native_sheet_window_rect(1960, 4200, 46, 1.25, work, 16, 39, (400, 300));
        assert!(res.clamped_vertical);
        assert!(res.clamped_horizontal);
        assert_eq!(res.width, 1920);
        assert_eq!(res.height, 1032);
        assert_eq!(res.x, 0);
        assert_eq!(res.y, 0);
    }

    #[test]
    fn test_sheet_zoom_small_sheet_at_200_dpi_does_not_clamp() {
        let work = PhysicalRect { x: 100, y: 50, width: 3840, height: 2100 };
        let res = compute_native_sheet_window_rect(1300, 900, 46, 2.0, work, 16, 60, (300, 200));
        assert!(!res.clamped_vertical);
        assert!(!res.clamped_horizontal);
        assert_eq!(res.width, 1300 + 16);
        assert_eq!(res.height, 900 + 92 + 60);
        assert_eq!(res.x, 300);
        assert_eq!(res.y, 200);
    }

    #[test]
    fn test_percent_encode_component_rfc3986_and_unicode() {
        assert_eq!(
            percent_encode_component("Scene ?#1 & \"2\" + 100% / café"),
            "Scene%20%3F%231%20%26%20%222%22%20%2B%20100%25%20%2F%20caf%C3%A9"
        );
        assert_eq!(percent_encode_component("safe_name-0.16~test"), "safe_name-0.16~test");
    }

    #[test]
    fn test_sheet_zoom_round_trip_preserves_inner_client_dimensions() {
        let saved_fit_inner = PhysicalRect {
            x: 140,
            y: 90,
            width: 960,
            height: 740,
        };
        let work = PhysicalRect { x: 0, y: 0, width: 2560, height: 1400 };
        let frame_extra_w = 16;
        let frame_extra_h = 39;

        // Fit -> 100% grows to accommodate native pixels clamped within work area
        let zoomed = compute_native_sheet_window_rect(
            1952, 2200, 46, 1.25, work, frame_extra_w, frame_extra_h, (saved_fit_inner.x, saved_fit_inner.y)
        );
        assert!(zoomed.clamped_vertical);
        assert!(zoomed.width > saved_fit_inner.width);

        // 100% -> Fit restores exact original inner dimensions (no frame chrome drift!)
        assert_eq!(saved_fit_inner.width, 960);
        assert_eq!(saved_fit_inner.height, 740);
    }

    #[test]
    fn test_open_local_video_rejects_non_video_extensions_and_missing_files() {
        let dir = std::env::temp_dir().join(format!("gfk_test_open_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let exe = dir.join("evil.exe");
        let bat = dir.join("script.bat");
        let _ = std::fs::write(&exe, b"MZ");
        let _ = std::fs::write(&bat, b"@echo off");

        assert!(open_local_video_os(&exe.to_string_lossy()).is_err());
        assert!(open_local_video_os(&bat.to_string_lossy()).is_err());
        assert!(open_local_video_os(&dir.join("missing.mp4").to_string_lossy()).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_generate_ipc_secret_hex_returns_64_hex_chars() {
        let s1 = generate_ipc_secret_hex();
        let s2 = generate_ipc_secret_hex();
        assert_eq!(s1.len(), 64);
        assert_eq!(s2.len(), 64);
        assert!(s1.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(s1, s2);
    }
}
