import React, { useEffect, useRef, useState } from 'react';
import { Download, Maximize2, Minimize2, RefreshCw, X } from 'lucide-react';
import { downloadAuthenticatedAsset, setClientSession, setSheetViewerZoomNative, sheetImageUrl } from '../api/client';
import type { ProfileId } from '../types';

interface SheetViewerProps {
  videoId: number;
  title: string;
  profile: ProfileId;
  epoch: number;
  onClose?: () => void;
}

/**
 * Screenshot Sheet Viewer supporting Fit <-> 100% native physical pixels.
 *
 * In the Windows Tauri shell:
 * - Switching Fit -> 100% invokes `set_sheet_viewer_zoom("native", naturalWidth, naturalHeight)`
 *   which resizes the ACTUAL OS window to fit within the current monitor's usable workArea,
 *   accounting for high-DPI scaleFactor, and enables smooth scrolling at native pixel scale
 *   when the sheet is taller than the screen.
 * - Switching 100% -> Fit restores the previously saved fitted OS window geometry!
 */
export const SheetViewerWindow: React.FC<SheetViewerProps> = ({
  videoId,
  title,
  profile,
  epoch,
  onClose,
}) => {
  const [zoomMode, setZoomMode] = useState<'fit' | 'native'>('fit');
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number } | null>(null);
  const naturalSizeRef = useRef<{ w: number; h: number } | null>(null);
  naturalSizeRef.current = naturalSize;
  const [scaleFactor, setScaleFactor] = useState<number>(
    typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1,
  );
  const [statusNote, setStatusNote] = useState<string>('Fit to window');
  const [imgSrc, setImgSrc] = useState<string>('');
  const [errorMsg, setErrorMsg] = useState<string>('');
  const [retryTick, setRetryTick] = useState<number>(0);
  const [activeEpoch, setActiveEpoch] = useState<number>(epoch);

  useEffect(() => {
    setActiveEpoch(epoch);
  }, [epoch]);

  // Reset zoom and measured dimensions when switching videos
  useEffect(() => {
    setZoomMode('fit');
    setNaturalSize(null);
  }, [videoId, profile, activeEpoch]);

  // Listen for native Tauri window reload event when reusing an open sheet window after regeneration
  useEffect(() => {
    const onReload = (evt: Event) => {
      const detail = (evt as CustomEvent<{ epoch?: number }>).detail;
      if (detail && typeof detail.epoch === 'number') {
        setActiveEpoch(detail.epoch);
      }
      setZoomMode((prev) => {
        if (prev === 'native' && !onClose) {
          const ns = naturalSizeRef.current;
          setSheetViewerZoomNative('fit', ns?.w || 960, ns?.h || 740, 46).catch(() => {});
        }
        return 'fit';
      });
      setNaturalSize(null);
      setRetryTick((t) => t + 1);
    };
    window.addEventListener('fk-sheet-reload', onReload);
    return () => window.removeEventListener('fk-sheet-reload', onReload);
  }, [onClose]);

  useEffect(() => {
    setClientSession(profile, activeEpoch);
    // Load full-resolution original JPEG with profile/epoch headers via blob URL
    const ac = new AbortController();
    let active = true;
    let objUrl = '';
    setImgSrc('');
    setErrorMsg('');
    setStatusNote('Loading full-resolution screenshot sheet…');
    const url = sheetImageUrl(videoId, false, false, Date.now());
    const ipcTok = (window as any).__FRAMEKEEP_IPC_TOKEN__;
    const headers: Record<string, string> = {
      'X-Framekeep-Profile': profile,
      'X-Framekeep-Epoch': String(activeEpoch),
    };
    if (ipcTok) headers['X-Framekeep-IPC-Token'] = ipcTok;
    fetch(url, { headers, signal: ac.signal })
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.blob();
      })
      .then((blob) => {
        if (!active) return;
        if (!blob || blob.size === 0) throw new Error('Empty screenshot sheet payload');
        objUrl = URL.createObjectURL(blob);
        setImgSrc(objUrl);
      })
      .catch((err) => {
        if (err?.name === 'AbortError') return;
        if (active) {
          const msg = err?.message || 'Failed to load screenshot sheet';
          setErrorMsg(msg);
          setStatusNote(`Could not load sheet: ${msg}`);
        }
      });

    return () => {
      active = false;
      ac.abort();
      if (objUrl) URL.revokeObjectURL(objUrl);
    };
  }, [videoId, profile, activeEpoch, retryTick]);

  const switchMode = async (nextMode: 'fit' | 'native') => {
    if (!naturalSize) return;
    setZoomMode(nextMode);
    const dpr = window.devicePixelRatio || 1;
    setScaleFactor(dpr);
    // Inline modal fallback MUST NOT resize the main Tauri OS window!
    if (onClose) {
      setStatusNote(
        nextMode === 'native'
          ? `100% native (${naturalSize.w}×${naturalSize.h}px)`
          : 'Fit to window',
      );
      return;
    }
    try {
      const res = await setSheetViewerZoomNative(nextMode, naturalSize.w, naturalSize.h, 46);
      if (res) {
        setScaleFactor(res.scale_factor || dpr);
        if (nextMode === 'native') {
          setStatusNote(
            `100% native (${naturalSize.w}×${naturalSize.h}px @ ${Math.round((res.scale_factor || dpr) * 100)}% DPI${res.clamped_vertical ? ' — scroll vertically' : ''})`,
          );
        } else {
          setStatusNote('Fit to window (restored)');
        }
      } else {
        setStatusNote(
          nextMode === 'native'
            ? `100% native (${naturalSize.w}×${naturalSize.h}px)`
            : 'Fit to window',
        );
      }
    } catch (err: any) {
      setStatusNote(err?.message || 'Zoom updated');
    }
  };

  // Keyboard shortcuts: 'f' toggles Fit <-> 100%, Escape closes sheet viewer
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.key === 'f' || e.key === 'F') && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        if (naturalSize) {
          switchMode(zoomMode === 'fit' ? 'native' : 'fit');
        }
      } else if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        if (onClose) onClose();
        else window.close();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [zoomMode, naturalSize, onClose]);

  const handleExport = async () => {
    setStatusNote('Exporting full-resolution JPEG…');
    try {
      await downloadAuthenticatedAsset(
        sheetImageUrl(videoId, false, true),
        `${title || `video_${videoId}`}_sheet.jpg`,
      );
      setStatusNote(zoomMode === 'native' ? '100% native — JPEG exported' : 'Fit to window — JPEG exported');
    } catch (err: any) {
      setStatusNote(err?.message || 'Export failed');
    }
  };

  // In native 100% mode on high-DPI Windows displays, CSS logical pixels = physical pixels / scaleFactor
  const nativeCssW = naturalSize ? Math.round(naturalSize.w / Math.max(0.5, scaleFactor)) : undefined;
  const nativeCssH = naturalSize ? Math.round(naturalSize.h / Math.max(0.5, scaleFactor)) : undefined;

  return (
    <div className="sheet-viewer-root" data-testid="sheet-viewer">
      <div className="sheet-viewer-toolbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
          <strong style={{ whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis', maxWidth: 380 }}>
            {title || `Sheet #${videoId}`}
          </strong>
          <span style={{ fontSize: 12, color: 'rgba(203, 213, 225, 0.8)' }} data-testid="sheet-zoom-status">
            {statusNote}
          </span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button
            className={zoomMode === 'fit' ? 'active-zoom' : ''}
            onClick={() => switchMode('fit')}
            disabled={!naturalSize}
            data-testid="sheet-btn-fit"
            title="Fit to window (F)"
          >
            <Minimize2 size={14} /> Fit
          </button>
          <button
            className={zoomMode === 'native' ? 'active-zoom' : ''}
            onClick={() => switchMode('native')}
            disabled={!naturalSize}
            data-testid="sheet-btn-100"
            title="100% native pixel size (F)"
          >
            <Maximize2 size={14} /> 100%
          </button>
          <button type="button" onClick={handleExport} data-testid="sheet-btn-export">
            <Download size={14} /> Export JPEG
          </button>
          {onClose && (
            <button onClick={onClose} title="Close">
              <X size={14} /> Close
            </button>
          )}
        </div>
      </div>

      <div className={`sheet-viewer-canvas ${zoomMode === 'fit' ? 'fit-mode' : 'native-mode'}`}>
        {imgSrc ? (
          <img
            src={imgSrc}
            alt={`Screenshot sheet for ${title}`}
            onClick={() => { if (naturalSize) void switchMode(zoomMode === 'fit' ? 'native' : 'fit'); }}
            title={naturalSize ? (zoomMode === 'fit' ? 'Click to zoom to 100% (F)' : 'Click to fit window (F)') : undefined}
            onLoad={(e) => {
              const img = e.currentTarget;
              setNaturalSize({ w: img.naturalWidth, h: img.naturalHeight });
              setStatusNote(`Fit to window (${img.naturalWidth}×${img.naturalHeight}px)`);
            }}
            onError={() => {
              setImgSrc('');
              setErrorMsg('Browser could not decode the screenshot sheet image.');
              setStatusNote('Image decode failed');
            }}
            style={
              zoomMode === 'native' && nativeCssW && nativeCssH
                ? { width: `${nativeCssW}px`, height: `${nativeCssH}px`, maxWidth: 'none', maxHeight: 'none', cursor: 'zoom-out' }
                : { cursor: naturalSize ? 'zoom-in' : 'default' }
            }
          />
        ) : errorMsg ? (
          <div style={{ padding: 40, textAlign: 'center', color: '#fca5a5' }}>
            <div style={{ marginBottom: 12 }}>Could not load screenshot sheet: {errorMsg}</div>
            <button type="button" onClick={() => setRetryTick((t) => t + 1)}>
              <RefreshCw size={14} /> Retry
            </button>
          </div>
        ) : (
          <div style={{ padding: 40, color: 'rgba(203, 213, 225, 0.78)' }}>Loading full-resolution screenshot sheet…</div>
        )}
      </div>
    </div>
  );
};
