pub mod win_native;

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, PhysicalPosition, PhysicalSize, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use win_native::{
    compute_native_sheet_window_rect, generate_ipc_secret_hex, open_local_video_os,
    percent_encode_component, pick_folder_os, show_in_explorer_os, ChildJobObject, PhysicalRect,
    SheetZoomResult,
};

struct WorkerState {
    child: Mutex<Option<Child>>,
    shutting_down: AtomicBool,
    ipc_port: AtomicU16,
    ipc_secret: String,
    reuse_existing: bool,
    job_object: Option<ChildJobObject>,
}

struct SheetWindowGeometryState {
    saved_fit: Mutex<HashMap<String, PhysicalRect>>,
}

struct TrayServerState {
    minimize_to_tray: AtomicBool,
}

fn read_minimize_to_tray_from_json(raw: &str) -> bool {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
        return false;
    };
    val.get("remote")
        .and_then(|r| r.get("minimize_to_tray"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

fn load_initial_minimize_to_tray() -> bool {
    let Some(log_path) = worker_log_path() else {
        return false;
    };
    let Some(dir) = log_path.parent() else {
        return false;
    };
    let cfg_path = dir.join("config.json");
    let Ok(raw) = fs::read_to_string(cfg_path) else {
        return false;
    };
    read_minimize_to_tray_from_json(&raw)
}

fn restore_main_window(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
    }
}

#[tauri::command]
fn get_minimize_to_tray(state: tauri::State<'_, TrayServerState>) -> bool {
    state.minimize_to_tray.load(Ordering::Relaxed)
}

#[tauri::command]
fn set_minimize_to_tray(enabled: bool, state: tauri::State<'_, TrayServerState>) -> bool {
    state.minimize_to_tray.store(enabled, Ordering::Relaxed);
    enabled
}

#[tauri::command]
fn hide_to_tray(app: AppHandle) -> Result<(), String> {
    if let Some(win) = app.get_webview_window("main") {
        win.hide().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn find_python_worker_command(port: u16) -> Option<(PathBuf, Vec<String>, PathBuf)> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));

    // 1. Clean-PC installed runtime layout (<install_dir>\runtime\python\python.exe + <install_dir>\backend)
    let bundled_py = exe_dir.join("runtime").join("python").join("python.exe");
    let bundled_backend = exe_dir.join("backend");
    if bundled_py.is_file() && bundled_backend.is_dir() {
        return Some((
            bundled_py,
            vec!["-m".into(), "vhotpot.main".into(), "--host".into(), "127.0.0.1".into(), "--port".into(), port.to_string()],
            bundled_backend,
        ));
    }

    // 2. Development workspace layout (F:\FramekeeperG\.venv\Scripts\python.exe)
    let mut probe = exe_dir.clone();
    for _ in 0..5 {
        let venv_py = probe.join(".venv").join("Scripts").join("python.exe");
        let dev_backend = probe.join("backend");
        if venv_py.is_file() && dev_backend.is_dir() {
            return Some((
                venv_py,
                vec!["-m".into(), "vhotpot.main".into(), "--host".into(), "127.0.0.1".into(), "--port".into(), port.to_string()],
                dev_backend,
            ));
        }
        if !probe.pop() {
            break;
        }
    }
    None
}

fn migrate_legacy_dir(legacy: &Path, target: &Path) -> bool {
    if !legacy.is_dir() || target.exists() {
        return false;
    }
    if let Some(parent) = target.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::rename(legacy, target).is_ok()
}

fn resolve_data_dir(base: PathBuf, target_name: &str, legacy_names: &[&str]) -> PathBuf {
    let target = base.join(target_name);
    if target.exists() {
        return target;
    }
    for name in legacy_names {
        let legacy = base.join(name);
        if !legacy.is_dir() {
            continue;
        }
        if migrate_legacy_dir(&legacy, &target) {
            return target;
        }
        return legacy;
    }
    target
}

fn absolutize_data_dir(dir: PathBuf) -> PathBuf {
    if dir.is_absolute() {
        dir
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(&dir))
            .unwrap_or(dir)
    }
}

fn data_dir_path() -> Option<PathBuf> {
    let dir = if let Some(override_dir) = std::env::var_os("VHOTPOT_DATA_DIR").or_else(|| std::env::var_os("FRAMEKEEP_DATA_DIR")) {
        absolutize_data_dir(PathBuf::from(override_dir))
    } else if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        resolve_data_dir(PathBuf::from(local), "vHotpot", &["GFramekeep", "Framekeep"])
    } else {
        let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
        resolve_data_dir(PathBuf::from(home), ".vhotpot", &[".gframekeep", ".framekeep"])
    };
    let _ = fs::create_dir_all(&dir);
    Some(dir)
}

fn worker_log_path() -> Option<PathBuf> {
    Some(data_dir_path()?.join("worker.log"))
}

fn runtime_ipc_path() -> Option<PathBuf> {
    Some(data_dir_path()?.join("runtime_ipc.json"))
}

fn read_runtime_ipc_from_path(path: &Path) -> Option<(u16, String)> {
    let raw = fs::read_to_string(path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let port = val.get("port").and_then(|v| v.as_u64()).and_then(|p| u16::try_from(p).ok()).filter(|&p| p > 0)?;
    let secret = val.get("secret").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    Some((port, secret))
}

fn write_runtime_ipc_to_path(path: &Path, port: u16, secret: &str) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let payload = serde_json::json!({
        "port": port,
        "secret": secret,
        "version": env!("CARGO_PKG_VERSION"),
    });
    let Ok(bytes) = serde_json::to_vec(&payload) else {
        return;
    };
    let tmp = path.with_extension("json.tmp");
    if fs::write(&tmp, bytes).is_ok() {
        let _ = fs::rename(&tmp, path);
    }
}

fn remove_runtime_ipc_if_matching_at(path: &Path, port: u16, secret: &str) {
    if let Some((saved_port, saved_secret)) = read_runtime_ipc_from_path(path) {
        if saved_port == port && saved_secret == secret {
            let _ = fs::remove_file(path);
        }
    }
}

fn verify_ipc_secret(port: u16, ipc_secret: &str) -> bool {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(150)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
    let auth_hdr = if !ipc_secret.is_empty() {
        format!("X-VHotpot-IPC-Token: {ipc_secret}\r\nX-Framekeep-IPC-Token: {ipc_secret}\r\n")
    } else {
        String::new()
    };
    let req = format!(
        "GET /api/health HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n{auth_hdr}Connection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut raw = String::new();
    let _ = stream.read_to_string(&mut raw);
    let body = raw.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(body.trim()) else {
        return false;
    };
    parsed.get("pc_session").is_some()
}

fn probe_existing_vhotpot_worker(port: u16) -> Option<(String, String)> {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(150)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
    let req = format!(
        "GET /api/health HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut raw = String::new();
    let _ = stream.read_to_string(&mut raw);
    let body = raw.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    let parsed: serde_json::Value = serde_json::from_str(body.trim()).ok()?;
    let app_name = parsed.get("app").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let is_gfk = matches!(app_name.as_str(), "vHotpot" | "GFramekeep" | "Framekeep")
        || parsed.get("pc_session").is_some();
    if !is_gfk {
        return None;
    }
    let version = parsed
        .get("version")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    Some((app_name, version))
}

fn send_shutdown_request(port: u16, ipc_secret: &str) {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) {
        let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
        let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
        let auth_hdr = if !ipc_secret.is_empty() {
            format!("X-VHotpot-IPC-Token: {ipc_secret}\r\nX-Framekeep-IPC-Token: {ipc_secret}\r\n")
        } else {
            String::new()
        };
        let req = format!(
            "POST /api/system/shutdown HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
        );
        let _ = stream.write_all(req.as_bytes());
        let _ = stream.shutdown(std::net::Shutdown::Write);
        let mut drain = [0u8; 256];
        let _ = stream.read(&mut drain);
    }
}

fn resolve_ipc_port_for(preferred: u16) -> (u16, bool, String) {
    let saved_secret = runtime_ipc_path()
        .and_then(|p| read_runtime_ipc_from_path(&p))
        .filter(|(p, _)| *p == preferred)
        .map(|(_, s)| s)
        .unwrap_or_default();

    if std::env::var("VHOTPOT_EXTERNAL_WORKER").ok().as_deref() == Some("1")
        || std::env::var("FRAMEKEEP_EXTERNAL_WORKER").ok().as_deref() == Some("1")
    {
        return (preferred, true, saved_secret);
    }
    if let Some((app_name, ver)) = probe_existing_vhotpot_worker(preferred) {
        if app_name == "vHotpot" && ver == env!("CARGO_PKG_VERSION") {
            if verify_ipc_secret(preferred, &saved_secret) {
                return (preferred, true, saved_secret);
            }
            // A matching worker is already serving this catalogue. Retry the saved secret
            // instead of starting a second writer against the same data directory.
            for _ in 0..10 {
                std::thread::sleep(Duration::from_millis(100));
                let retry_secret = runtime_ipc_path()
                    .and_then(|p| read_runtime_ipc_from_path(&p))
                    .filter(|(p, _)| *p == preferred)
                    .map(|(_, s)| s)
                    .unwrap_or_default();
                if verify_ipc_secret(preferred, &retry_secret) {
                    return (preferred, true, retry_secret);
                }
            }
            return (preferred, true, saved_secret);
        }
        // Stale worker from an earlier version — ask it to shut down cleanly with its persisted secret
        send_shutdown_request(preferred, &saved_secret);
        let deadline = Instant::now() + Duration::from_millis(2000);
        while Instant::now() < deadline {
            if TcpListener::bind(("127.0.0.1", preferred)).is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    if TcpListener::bind(("127.0.0.1", preferred)).is_ok() {
        return (preferred, false, String::new());
    }
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", 0)) {
        let port = listener.local_addr().map(|a| a.port()).unwrap_or(preferred);
        drop(listener);
        return (port, false, String::new());
    }
    (preferred, false, String::new())
}

fn resolve_ipc_port() -> (u16, bool, String) {
    let preferred = std::env::var("VHOTPOT_IPC_PORT")
        .ok()
        .or_else(|| std::env::var("FRAMEKEEP_IPC_PORT").ok())
        .and_then(|s| s.trim().parse::<u16>().ok())
        .filter(|&p| p > 0)
        .unwrap_or(18421);
    resolve_ipc_port_for(preferred)
}

fn wait_for_worker_port(port: u16, timeout: Duration) -> bool {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_ok() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    false
}

fn spawn_python_worker(
    port: u16,
    reuse_existing: bool,
    ipc_secret: &str,
    job_object: Option<&ChildJobObject>,
    append_log: bool,
) -> Option<Child> {
    if reuse_existing
        || std::env::var("VHOTPOT_EXTERNAL_WORKER").ok().as_deref() == Some("1")
        || std::env::var("FRAMEKEEP_EXTERNAL_WORKER").ok().as_deref() == Some("1")
    {
        return None;
    }

    let (py_exe, args, backend_dir) = find_python_worker_command(port)?;
    let mut cmd = Command::new(&py_exe);
    cmd.args(&args)
        .current_dir(&backend_dir)
        .env_remove("PYTHONHOME")
        .env_remove("VIRTUAL_ENV")
        .env("PYTHONPATH", &backend_dir)
        .env("PYTHONUTF8", "1");
    if let Some(data_dir) = data_dir_path() {
        cmd.env("VHOTPOT_DATA_DIR", &data_dir);
        cmd.env("FRAMEKEEP_DATA_DIR", &data_dir);
        cmd.arg("--data-dir").arg(&data_dir);
    }
    if !ipc_secret.is_empty() {
        cmd.env("VHOTPOT_IPC_SECRET", ipc_secret);
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            cmd.env("VHOTPOT_APP_DIR", dir);
            let bundled_models = dir.join("models_bundled");
            if bundled_models.is_dir() {
                cmd.env("VHOTPOT_BUNDLED_MODELS_DIR", bundled_models);
            }
        }
    }

    if let Some(log_path) = worker_log_path() {
        let mut opts = OpenOptions::new();
        opts.create(true).write(true);
        if append_log {
            opts.append(true);
        } else {
            opts.truncate(true);
        }
        if let Ok(out_file) = opts.open(&log_path) {
            if let Ok(err_file) = out_file.try_clone() {
                cmd.stdout(Stdio::from(out_file)).stderr(Stdio::from(err_file));
            }
        }
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().ok()?;
    if let Some(job) = job_object {
        job.assign_child(&child);
    }
    // Wait up to 8 seconds for the local IPC server to bind before displaying the main window
    let deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            break;
        }
        if wait_for_worker_port(port, Duration::from_millis(250)) {
            break;
        }
    }
    Some(child)
}

fn stop_python_worker(state: &WorkerState) {
    if state.shutting_down.swap(true, Ordering::SeqCst) {
        return;
    }
    // Do NOT kill an existing external/primary worker when closing a secondary window!
    if state.reuse_existing {
        return;
    }
    let port = state.ipc_port.load(Ordering::SeqCst);
    // Ask worker to gracefully flush databases, unload VLMs, clear SU HLS cache & stop LAN listener
    send_shutdown_request(port, &state.ipc_secret);

    if let Ok(mut guard) = state.child.lock() {
        if let Some(mut child) = guard.take() {
            let deadline = Instant::now() + Duration::from_millis(4500);
            let mut exited = false;
            while Instant::now() < deadline {
                match child.try_wait() {
                    Ok(Some(_)) => {
                        exited = true;
                        break;
                    }
                    Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                    Err(_) => break,
                }
            }
            if !exited {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
    if let Some(ipc_path) = runtime_ipc_path() {
        remove_runtime_ipc_if_matching_at(&ipc_path, port, &state.ipc_secret);
    }
}

#[tauri::command]
async fn open_local_video(path: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || open_local_video_os(&path))
        .await
        .map_err(|e| format!("Open video failed: {e}"))?
}

#[tauri::command]
async fn show_in_explorer(path: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || show_in_explorer_os(&path))
        .await
        .map_err(|e| format!("Show in Explorer failed: {e}"))?
}

#[tauri::command]
async fn pick_folder_dialog() -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(pick_folder_os)
        .await
        .map_err(|e| format!("Folder picker failed: {e}"))?
}

#[tauri::command]
async fn open_sheet_viewer_window(
    app: tauri::AppHandle,
    worker_state: tauri::State<'_, Arc<WorkerState>>,
    video_id: i64,
    title: String,
    profile: String,
    epoch: i64,
) -> Result<(), String> {
    let safe_profile = if profile == "superuser" { "superuser" } else { "default" };
    let label = format!("sheet-{safe_profile}-{video_id}");
    if let Some(existing) = app.get_webview_window(&label) {
        let _ = existing.set_title(&format!("vHotpot Sheet — {title}"));
        let reload_js = format!(
            "window.dispatchEvent(new CustomEvent('vh-sheet-reload', {{ detail: {{ epoch: {epoch}, profile: '{safe_profile}' }} }}));"
        );
        let _ = existing.eval(&reload_js);
        let _ = existing.unminimize();
        let _ = existing.show();
        let _ = existing.set_focus();
        return Ok(());
    }
    let ipc_port = worker_state.ipc_port.load(Ordering::SeqCst);
    let ipc_secret = &worker_state.ipc_secret;
    let encoded_title = percent_encode_component(&title);
    let encoded_profile = percent_encode_component(safe_profile);
    let url = format!(
        "index.html?sheetVideoId={video_id}&title={encoded_title}&profile={encoded_profile}&epoch={epoch}"
    );
    WebviewWindowBuilder::new(&app, &label, WebviewUrl::App(url.into()))
        .title(format!("vHotpot Sheet — {title}"))
        .inner_size(960.0, 740.0)
        .min_inner_size(480.0, 360.0)
        .resizable(true)
        .initialization_script(format!(
            "window.__VHOTPOT_API_BASE__ = 'http://127.0.0.1:{ipc_port}'; window.__VHOTPOT_IPC_TOKEN__ = '{ipc_secret}';"
        ))
        .build()
        .map_err(|e| format!("Failed to open sheet viewer window: {e}"))?;
    Ok(())
}

#[tauri::command]
async fn close_all_sheet_windows(
    app: tauri::AppHandle,
    geom_state: tauri::State<'_, SheetWindowGeometryState>,
) -> Result<usize, String> {
    let mut closed = 0usize;
    for (label, win) in app.webview_windows() {
        if label.starts_with("sheet-") {
            if win.close().is_ok() {
                closed += 1;
            }
        }
    }
    if let Ok(mut map) = geom_state.saved_fit.lock() {
        map.clear();
    }
    Ok(closed)
}

/// Resize the actual Windows OS window when switching between Fit and 100% native pixels.
#[tauri::command]
async fn set_sheet_viewer_zoom(
    window: tauri::WebviewWindow,
    geom_state: tauri::State<'_, SheetWindowGeometryState>,
    mode: String,
    image_width: u32,
    image_height: u32,
    toolbar_height: u32,
) -> Result<SheetZoomResult, String> {
    let label = window.label().to_string();
    let sf = window.scale_factor().unwrap_or(1.0);

    if mode == "fit" {
        let saved = geom_state
            .saved_fit
            .lock()
            .map_err(|e| e.to_string())?
            .remove(&label);
        if let Some(rect) = saved {
            // Restore position BEFORE size so cross-monitor DPI changes rescale properly
            let _ = window.unmaximize();
            window
                .set_position(PhysicalPosition::new(rect.x, rect.y))
                .map_err(|e| e.to_string())?;
            window
                .set_size(PhysicalSize::new(rect.width, rect.height))
                .map_err(|e| e.to_string())?;
            return Ok(SheetZoomResult {
                x: rect.x,
                y: rect.y,
                width: rect.width,
                height: rect.height,
                scale_factor: sf,
                clamped_horizontal: false,
                clamped_vertical: false,
            });
        }
        let cur_sz = window.outer_size().map_err(|e| e.to_string())?;
        let cur_pos = window.outer_position().map_err(|e| e.to_string())?;
        return Ok(SheetZoomResult {
            x: cur_pos.x,
            y: cur_pos.y,
            width: cur_sz.width,
            height: cur_sz.height,
            scale_factor: sf,
            clamped_horizontal: false,
            clamped_vertical: false,
        });
    }

    // Unmaximize before capturing Fit geometry & resizing to native pixels
    if window.is_maximized().unwrap_or(false) {
        let _ = window.unmaximize();
    }

    // Fit -> 100% native pixels: save fitted INNER client size + outer position BEFORE resizing
    // (window.set_size operates on inner client size, avoiding frame-chrome drift on Fit restore)
    let outer_pos = window.outer_position().map_err(|e| e.to_string())?;
    let outer_sz = window.outer_size().map_err(|e| e.to_string())?;
    let inner_sz = window.inner_size().map_err(|e| e.to_string())?;
    let frame_extra_w = outer_sz.width.saturating_sub(inner_sz.width);
    let frame_extra_h = outer_sz.height.saturating_sub(inner_sz.height);

    {
        let mut map = geom_state.saved_fit.lock().map_err(|e| e.to_string())?;
        map.entry(label).or_insert(PhysicalRect {
            x: outer_pos.x,
            y: outer_pos.y,
            width: inner_sz.width,
            height: inner_sz.height,
        });
    }

    let monitor = window
        .current_monitor()
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "Could not determine current monitor".to_string())?;
    let wa = monitor.work_area();
    let work_rect = PhysicalRect {
        x: wa.position.x,
        y: wa.position.y,
        width: wa.size.width,
        height: wa.size.height,
    };

    let target = compute_native_sheet_window_rect(
        image_width,
        image_height,
        toolbar_height,
        sf,
        work_rect,
        frame_extra_w,
        frame_extra_h,
        (outer_pos.x, outer_pos.y),
    );

    // Resize actual Windows OS window client area (outer minus frame chrome) and position within monitor workArea
    let target_inner_w = target.width.saturating_sub(frame_extra_w).max(240);
    let target_inner_h = target.height.saturating_sub(frame_extra_h).max(200);
    window
        .set_position(PhysicalPosition::new(target.x, target.y))
        .map_err(|e| e.to_string())?;
    window
        .set_size(PhysicalSize::new(target_inner_w, target_inner_h))
        .map_err(|e| e.to_string())?;

    Ok(target)
}

#[cfg(windows)]
struct DesktopStartupLock(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
impl Drop for DesktopStartupLock {
    fn drop(&mut self) {
        unsafe {
            windows_sys::Win32::System::Threading::ReleaseMutex(self.0);
            windows_sys::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

#[cfg(windows)]
fn acquire_desktop_startup_lock() -> Option<DesktopStartupLock> {
    use windows_sys::Win32::Foundation::{WAIT_ABANDONED, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{CreateMutexW, WaitForSingleObject};
    let name: Vec<u16> = "Local\\vHotpotDesktopStartup\0".encode_utf16().collect();
    let handle = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
    if handle.is_null() {
        return None;
    }
    let wait = unsafe { WaitForSingleObject(handle, 60_000) };
    if wait == WAIT_OBJECT_0 || wait == WAIT_ABANDONED {
        Some(DesktopStartupLock(handle))
    } else {
        unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };
        None
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    #[cfg(windows)]
    let startup_lock = acquire_desktop_startup_lock();
    let (ipc_port, reuse_existing, existing_secret) = resolve_ipc_port();
    let ipc_secret = if reuse_existing {
        existing_secret
    } else {
        generate_ipc_secret_hex()
    };
    let job_object = if reuse_existing {
        None
    } else {
        ChildJobObject::new_kill_on_close()
    };
    let worker_child = spawn_python_worker(ipc_port, reuse_existing, &ipc_secret, job_object.as_ref(), false);
    if !reuse_existing && worker_child.is_some() {
        if let Some(ipc_path) = runtime_ipc_path() {
            write_runtime_ipc_to_path(&ipc_path, ipc_port, &ipc_secret);
        }
    }
    // Hold the mutex only through worker attach/spawn so a second launch can attach
    // to the already-running catalogue instead of waiting for the first window to exit.
    #[cfg(windows)]
    drop(startup_lock);
    let worker_state = Arc::new(WorkerState {
        child: Mutex::new(worker_child),
        shutting_down: AtomicBool::new(false),
        ipc_port: AtomicU16::new(ipc_port),
        ipc_secret: ipc_secret.clone(),
        reuse_existing,
        job_object,
    });

    // Background supervisor: auto-restart worker with exponential backoff (resets after 5m healthy uptime)
    if !reuse_existing
        && std::env::var("VHOTPOT_EXTERNAL_WORKER").ok().as_deref() != Some("1")
        && std::env::var("FRAMEKEEP_EXTERNAL_WORKER").ok().as_deref() != Some("1")
    {
        let ws = Arc::clone(&worker_state);
        std::thread::spawn(move || {
            let addr: SocketAddr = ([127, 0, 0, 1], ipc_port).into();
            let mut backoff_secs = 3u64;
            let mut restarts = 0u32;
            let mut last_spawn = Instant::now();
            loop {
                std::thread::sleep(Duration::from_secs(backoff_secs));
                if ws.shutting_down.load(Ordering::SeqCst) {
                    break;
                }
                let mut needs_respawn = false;
                if let Ok(mut guard) = ws.child.lock() {
                    if ws.shutting_down.load(Ordering::SeqCst) {
                        break;
                    }
                    if let Some(ref mut ch) = *guard {
                        if let Ok(Some(_)) = ch.try_wait() {
                            *guard = None;
                            needs_respawn = TcpStream::connect_timeout(&addr, Duration::from_millis(150)).is_err();
                        } else if last_spawn.elapsed() > Duration::from_secs(300) && restarts > 0 {
                            restarts = 0;
                            backoff_secs = 3;
                        }
                    } else {
                        needs_respawn = TcpStream::connect_timeout(&addr, Duration::from_millis(150)).is_err();
                    }
                }
                if needs_respawn {
                    if ws.shutting_down.load(Ordering::SeqCst) || restarts >= 5 {
                        break;
                    }
                    restarts += 1;
                    backoff_secs = (backoff_secs * 2).min(24);
                    last_spawn = Instant::now();
                    if let Some(new_child) = spawn_python_worker(
                        ipc_port,
                        false,
                        &ws.ipc_secret,
                        ws.job_object.as_ref(),
                        true,
                    ) {
                        if let Ok(mut guard) = ws.child.lock() {
                            if !ws.shutting_down.load(Ordering::SeqCst) {
                                *guard = Some(new_child);
                            } else {
                                let mut c = new_child;
                                let _ = c.kill();
                                let _ = c.wait();
                            }
                        }
                    }
                }
            }
        });
    }

    let initial_minimize_to_tray = load_initial_minimize_to_tray();

    let app = tauri::Builder::default()
        .append_invoke_initialization_script(format!(
            "window.__VHOTPOT_API_BASE__ = 'http://127.0.0.1:{ipc_port}'; window.__VHOTPOT_IPC_TOKEN__ = '{ipc_secret}';"
        ))
        .manage(worker_state)
        .manage(SheetWindowGeometryState {
            saved_fit: Mutex::new(HashMap::new()),
        })
        .manage(TrayServerState {
            minimize_to_tray: AtomicBool::new(initial_minimize_to_tray),
        })
        .setup(|app| {
            let open_item = MenuItem::with_id(app, "open", "Open vHotpot", true, None::<&str>)?;
            let hide_item = MenuItem::with_id(app, "hide_tray", "Hide to Tray (Server Mode)", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "Quit vHotpot", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&open_item, &hide_item, &quit_item])?;

            let mut tray_builder = TrayIconBuilder::with_id("vhotpot-tray")
                .tooltip("vHotpot — iOS Companion Server")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id().as_ref() {
                    "open" => restore_main_window(app),
                    "hide_tray" => {
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.hide();
                        }
                    }
                    "quit" => {
                        let state = app.state::<Arc<WorkerState>>();
                        stop_python_worker(&state);
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    }
                    | TrayIconEvent::DoubleClick {
                        button: MouseButton::Left,
                        ..
                    } = event
                    {
                        restore_main_window(tray.app_handle());
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            let _ = tray_builder.build(app)?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            open_local_video,
            show_in_explorer,
            pick_folder_dialog,
            open_sheet_viewer_window,
            close_all_sheet_windows,
            set_sheet_viewer_zoom,
            get_minimize_to_tray,
            set_minimize_to_tray,
            hide_to_tray,
        ])
        .on_window_event(|window, event| {
            let label = window.label().to_string();
            if label == "main" {
                match event {
                    WindowEvent::Resized(_) => {
                        let tray_state = window.state::<TrayServerState>();
                        if tray_state.minimize_to_tray.load(Ordering::Relaxed)
                            && window.is_minimized().unwrap_or(false)
                        {
                            let _ = window.hide();
                        }
                    }
                    WindowEvent::CloseRequested { .. } | WindowEvent::Destroyed => {
                        let app_h = window.app_handle();
                        for (wl, w) in app_h.webview_windows() {
                            if wl.starts_with("sheet-") {
                                let _ = w.close();
                            }
                        }
                        let state = window.state::<Arc<WorkerState>>();
                        stop_python_worker(&state);
                    }
                    _ => {}
                }
            } else if label.starts_with("sheet-") {
                if let WindowEvent::Destroyed = event {
                    let geom = window.state::<SheetWindowGeometryState>();
                    if let Ok(mut map) = geom.saved_fit.lock() {
                        map.remove(&label);
                    };
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building vHotpot Tauri application");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            let state = app_handle.state::<Arc<WorkerState>>();
            stop_python_worker(&state);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{
        read_minimize_to_tray_from_json, read_runtime_ipc_from_path,
        remove_runtime_ipc_if_matching_at, resolve_ipc_port_for, write_runtime_ipc_to_path,
    };
    use std::net::TcpListener;

    #[test]
    fn resolve_ipc_port_falls_back_when_preferred_port_occupied() {
        let occupied = TcpListener::bind(("127.0.0.1", 0)).expect("bind ephemeral test port");
        let preferred = occupied.local_addr().unwrap().port();
        let (chosen, reuse, _secret) = resolve_ipc_port_for(preferred);
        assert!(!reuse);
        assert_ne!(chosen, 0);
        assert_ne!(chosen, preferred);
    }

    #[test]
    fn runtime_ipc_json_roundtrip_and_conditional_remove() {
        let tmp_path = std::env::temp_dir().join(format!(
            "vhotpot_ipc_test_{}.json",
            std::process::id()
        ));
        write_runtime_ipc_to_path(&tmp_path, 19421, "abc123secret");
        assert_eq!(
            read_runtime_ipc_from_path(&tmp_path),
            Some((19421, "abc123secret".to_string()))
        );
        // Wrong secret must NOT remove file
        remove_runtime_ipc_if_matching_at(&tmp_path, 19421, "wrong");
        assert!(tmp_path.is_file());
        // Matching port + secret removes file cleanly
        remove_runtime_ipc_if_matching_at(&tmp_path, 19421, "abc123secret");
        assert!(!tmp_path.is_file());
    }

    #[test]
    fn reads_minimize_to_tray_preference_safely() {
        assert!(read_minimize_to_tray_from_json(r#"{"remote":{"minimize_to_tray":true}}"#));
        assert!(!read_minimize_to_tray_from_json(r#"{"remote":{"minimize_to_tray":false}}"#));
        assert!(!read_minimize_to_tray_from_json(r#"{"remote":{}}"#));
        assert!(!read_minimize_to_tray_from_json(r#"{}"#));
        assert!(!read_minimize_to_tray_from_json("not json"));
    }
}
