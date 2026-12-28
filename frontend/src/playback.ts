import type { VideoItem } from './types';

/** Codecs WebView2 can be relied on to play directly. HEVC and AV1 often fail there. */
const WEBVIEW_DIRECT_CODECS = new Set(['h264', 'avc', 'avc1', 'h.264', 'x264']);

export interface PcStreamRequest {
  quality: 'auto' | 'native';
  codec: 'auto' | 'h264';
  supported_codecs: ['h264'];
  container: 'fmp4';
  for_share: false;
  force_hls: boolean;
}

export function normalizeVideoCodec(raw: string | null | undefined): string {
  return (raw || '').trim().toLowerCase();
}

/** Unknown codecs try direct play first. HEVC and AV1 go straight to H.264 HLS. */
export function webViewCanDirectPlay(codec: string | null | undefined): boolean {
  const normalized = normalizeVideoCodec(codec);
  if (!normalized) return true;
  return WEBVIEW_DIRECT_CODECS.has(normalized);
}

export function pcStreamRequest(codec: string | null | undefined, forceHls: boolean): PcStreamRequest {
  const useHls = forceHls || !webViewCanDirectPlay(codec);
  if (useHls) {
    return {
      quality: 'auto',
      codec: 'h264',
      supported_codecs: ['h264'],
      container: 'fmp4',
      for_share: false,
      force_hls: true,
    };
  }
  return {
    quality: 'native',
    codec: 'auto',
    supported_codecs: ['h264'],
    container: 'fmp4',
    for_share: false,
    force_hls: false,
  };
}

/**
 * Same resume rule as PUT /api/videos/{id}/playback in 1.0.7:
 * under 5 seconds, or within the last 12 seconds / 96% of duration, is not a resume point.
 */
export function resumableWatchFraction(
  position: number | null | undefined,
  duration: number | null | undefined,
): number | null {
  const pos = Number(position || 0);
  const dur = Number(duration || 0);
  if (!(pos >= 5) || !(dur > 0)) return null;
  if (pos >= Math.max(0, dur - 12) || pos / dur >= 0.96) return null;
  return Math.min(1, pos / dur);
}

export function watchProgressFraction(video: Pick<VideoItem, 'playback_position_sec' | 'duration'>): number | null {
  return resumableWatchFraction(video.playback_position_sec, video.duration);
}
