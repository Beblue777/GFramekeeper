import type { ProfileId } from '../types';

declare global {
  interface Window {
    __TAURI_INTERNALS__?: any;
    __FRAMEKEEP_API_BASE__?: string;
    __FRAMEKEEP_IPC_TOKEN__?: string;
  }
}

export function getIpcToken(): string {
  if (typeof window !== 'undefined' && typeof window.__FRAMEKEEP_IPC_TOKEN__ === 'string') {
    return window.__FRAMEKEEP_IPC_TOKEN__;
  }
  return '';
}

export function withIpcToken(url: string): string {
  const tok = getIpcToken();
  if (!tok) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}ipc_token=${encodeURIComponent(tok)}`;
}

export function isTauriEnv(): boolean {
  if (typeof window === 'undefined') return false;
  return Boolean(
    window.__TAURI_INTERNALS__
    || window.location.hostname === 'tauri.localhost'
    || window.location.protocol === 'tauri:',
  );
}

export function getApiBase(): string {
  if (typeof window !== 'undefined' && window.__FRAMEKEEP_API_BASE__) {
    return window.__FRAMEKEEP_API_BASE__;
  }
  if (isTauriEnv()) {
    return 'http://127.0.0.1:18421';
  }
  return '';
}

export interface SessionHeaderState {
  profile: ProfileId;
  epoch: number;
}

let currentSession: SessionHeaderState = { profile: 'default', epoch: 1 };

export function setClientSession(profile: ProfileId, epoch: number): void {
  currentSession = { profile, epoch };
}

export function getClientSession(): SessionHeaderState {
  return currentSession;
}

export async function apiRequest<T = any>(
  path: string,
  options: RequestInit & { skipEpochHeaders?: boolean } = {},
): Promise<T> {
  const { skipEpochHeaders, headers: extraHeaders, ...rest } = options;
  const headers: Record<string, string> = {};
  if (!(rest.body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
  }
  const ipcTok = getIpcToken();
  if (ipcTok) {
    headers['X-Framekeep-IPC-Token'] = ipcTok;
  }
  if (!skipEpochHeaders) {
    headers['X-Framekeep-Profile'] = currentSession.profile;
    headers['X-Framekeep-Epoch'] = String(currentSession.epoch);
  }
  if (extraHeaders) {
    Object.assign(headers, extraHeaders as Record<string, string>);
  }

  const resp = await fetch(`${getApiBase()}${path}`, { ...rest, headers });
  const text = await resp.text();
  let data: any = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { raw: text };
  }
  if (!resp.ok) {
    const detail = data?.detail || resp.statusText || `HTTP ${resp.status}`;
    const err = new Error(typeof detail === 'string' ? detail : JSON.stringify(detail)) as Error & { status?: number };
    err.status = resp.status;
    throw err;
  }
  return data as T;
}

export interface ConditionalResponse<T> {
  notModified: boolean;
  data?: T;
  etag: string | null;
}

export async function apiRequestConditional<T = any>(
  path: string,
  options: RequestInit & { etag?: string | null; skipEpochHeaders?: boolean } = {},
): Promise<ConditionalResponse<T>> {
  const { etag, skipEpochHeaders, headers: extraHeaders, ...rest } = options;
  const headers: Record<string, string> = {};
  if (!(rest.body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
  }
  const ipcTok = getIpcToken();
  if (ipcTok) {
    headers['X-Framekeep-IPC-Token'] = ipcTok;
  }
  if (!skipEpochHeaders) {
    headers['X-Framekeep-Profile'] = currentSession.profile;
    headers['X-Framekeep-Epoch'] = String(currentSession.epoch);
  }
  if (etag) {
    headers['If-None-Match'] = etag;
  }
  if (extraHeaders) {
    Object.assign(headers, extraHeaders as Record<string, string>);
  }

  const resp = await fetch(`${getApiBase()}${path}`, { ...rest, headers });
  const respEtag = resp.headers?.get?.('etag') || resp.headers?.get?.('ETag') || null;
  if (resp.status === 304) {
    return { notModified: true, etag: respEtag ?? etag ?? null };
  }
  const text = await resp.text();
  let data: any = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { raw: text };
  }
  if (!resp.ok) {
    const detail = data?.detail || resp.statusText || `HTTP ${resp.status}`;
    const err = new Error(typeof detail === 'string' ? detail : JSON.stringify(detail)) as Error & { status?: number };
    err.status = resp.status;
    throw err;
  }
  return { notModified: false, data: data as T, etag: respEtag };
}

export function assetUrl(profile: ProfileId, assetRel: string | null | undefined, cacheKey?: string | number): string {
  if (!assetRel) return '';
  const norm = assetRel.replace(/\\/g, '/');
  const params = new URLSearchParams({
    profile: currentSession.profile,
    epoch: String(currentSession.epoch),
  });
  const ipcTok = getIpcToken();
  if (ipcTok) params.set('ipc_token', ipcTok);
  if (cacheKey !== undefined) params.set('v', String(cacheKey));
  return `${getApiBase()}/api/assets/${profile}/${norm.split('/').map(encodeURIComponent).join('/')}?${params.toString()}`;
}

export function stillImageUrl(videoId: number, cacheKey?: string | number): string {
  const params = new URLSearchParams({
    profile: currentSession.profile,
    epoch: String(currentSession.epoch),
  });
  const ipcTok = getIpcToken();
  if (ipcTok) params.set('ipc_token', ipcTok);
  if (cacheKey !== undefined) params.set('v', String(cacheKey));
  return `${getApiBase()}/api/videos/${videoId}/still-image?${params.toString()}`;
}

export function sheetImageUrl(videoId: number, preview = false, download = false, cacheKey?: string | number): string {
  const params = new URLSearchParams({
    profile: currentSession.profile,
    epoch: String(currentSession.epoch),
  });
  const ipcTok = getIpcToken();
  if (ipcTok) params.set('ipc_token', ipcTok);
  if (preview) params.set('preview', '1');
  if (download) params.set('download', '1');
  if (cacheKey !== undefined) params.set('v', String(cacheKey));
  return `${getApiBase()}/api/videos/${videoId}/sheet-image?${params.toString()}`;
}

export async function downloadAuthenticatedAsset(url: string, fallbackFilename: string): Promise<void> {
  const ipcTok = getIpcToken();
  const headers: Record<string, string> = {
    'X-Framekeep-Profile': currentSession.profile,
    'X-Framekeep-Epoch': String(currentSession.epoch),
  };
  if (ipcTok) headers['X-Framekeep-IPC-Token'] = ipcTok;
  const resp = await fetch(url, { headers });
  if (!resp.ok) {
    throw new Error(`Export failed (HTTP ${resp.status})`);
  }
  const blob = await resp.blob();
  const disp = resp.headers.get('content-disposition') || '';
  const match = disp.match(/filename="?([^"]+)"?/i);
  const filename = (match?.[1] || fallbackFilename).replace(/[\\/:*?"<>|]/g, '_');
  const objUrl = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = objUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(objUrl), 2500);
}

// ---- Tauri Native Bridge Wrappers (gracefully degrade in browser preview) ----

async function tauriInvoke<T>(cmd: string, args?: Record<string, any>): Promise<T> {
  const { invoke } = await import('@tauri-apps/api/core');
  return invoke<T>(cmd, args);
}

export async function openLocalVideoNative(filePath: string): Promise<void> {
  if (isTauriEnv()) {
    await tauriInvoke('open_local_video', { path: filePath });
    return;
  }
  window.alert(`Local playback runs on the Windows PC via your media player:\n${filePath}`);
}

export async function showInExplorerNative(filePath: string): Promise<void> {
  if (isTauriEnv()) {
    await tauriInvoke('show_in_explorer', { path: filePath });
    return;
  }
  await apiRequest('/api/files/show-in-explorer', {
    method: 'POST',
    body: JSON.stringify({ path: filePath }),
  });
}

export async function openSheetViewerNative(videoId: number, title: string, profile: ProfileId, epoch: number): Promise<boolean> {
  if (isTauriEnv()) {
    await tauriInvoke('open_sheet_viewer_window', {
      videoId,
      title,
      profile,
      epoch,
    });
    return true;
  }
  return false;
}

export async function closeAllSheetWindowsNative(): Promise<void> {
  if (!isTauriEnv()) return;
  try {
    await tauriInvoke('close_all_sheet_windows');
  } catch {
    // ignore
  }
}

export async function setSheetViewerZoomNative(
  mode: 'fit' | 'native',
  imageWidth: number,
  imageHeight: number,
  toolbarHeight = 46,
): Promise<{ width: number; height: number; scale_factor: number; clamped_vertical: boolean; clamped_horizontal: boolean } | null> {
  if (!isTauriEnv()) return null;
  return tauriInvoke('set_sheet_viewer_zoom', {
    mode,
    imageWidth,
    imageHeight,
    toolbarHeight,
  });
}

export async function pickFolderNative(): Promise<string | null> {
  if (isTauriEnv()) {
    try {
      return await tauriInvoke<string | null>('pick_folder_dialog');
    } catch {
      return null;
    }
  }
  return null;
}

export async function setMinimizeToTrayNative(enabled: boolean): Promise<void> {
  if (!isTauriEnv()) return;
  try {
    await tauriInvoke('set_minimize_to_tray', { enabled });
  } catch {
    // ignore in non-desktop environments
  }
}

export async function hideToTrayNative(): Promise<void> {
  if (!isTauriEnv()) return;
  try {
    await tauriInvoke('hide_to_tray');
  } catch {
    // ignore
  }
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || Number.isNaN(seconds)) return '—';
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  return `${m}:${String(s).padStart(2, '0')}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (!bytes || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${val.toFixed(val >= 100 ? 0 : 1)} ${units[idx]}`;
}
