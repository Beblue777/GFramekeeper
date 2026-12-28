import { describe, expect, it } from 'vitest';
import { pcStreamRequest, resumableWatchFraction, webViewCanDirectPlay } from '../playback';

describe('PC playback helpers', () => {
  it('sends HEVC and AV1 straight to H.264 HLS and keeps H.264 on direct play', () => {
    expect(webViewCanDirectPlay('hevc')).toBe(false);
    expect(webViewCanDirectPlay('h265')).toBe(false);
    expect(webViewCanDirectPlay('av1')).toBe(false);
    expect(webViewCanDirectPlay('h264')).toBe(true);
    expect(webViewCanDirectPlay('x264')).toBe(true);
    expect(webViewCanDirectPlay(null)).toBe(true);

    expect(pcStreamRequest('hevc', false)).toMatchObject({
      codec: 'h264',
      quality: 'auto',
      force_hls: true,
      supported_codecs: ['h264'],
    });
    expect(pcStreamRequest('h264', false)).toMatchObject({
      quality: 'native',
      force_hls: false,
    });
    expect(pcStreamRequest('h264', true).force_hls).toBe(true);
  });

  it('hides resume progress under 5 seconds and near the end', () => {
    expect(resumableWatchFraction(4.9, 200)).toBeNull();
    expect(resumableWatchFraction(40, 200)).toBeCloseTo(0.2);
    expect(resumableWatchFraction(190, 200)).toBeNull();
    expect(resumableWatchFraction(97, 100)).toBeNull();
    expect(resumableWatchFraction(40, 0)).toBeNull();
  });
});
