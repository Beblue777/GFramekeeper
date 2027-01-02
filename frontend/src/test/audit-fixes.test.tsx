import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import App from '../App';
import { clearAllClientCaches } from '../api/cache';

const hlsState = vi.hoisted(() => ({
  last: null as null | { errorHandler?: (event: unknown, data: { fatal?: boolean }) => void; destroyed: boolean },
}));

vi.mock('hls.js', () => {
  class Hls {
    static isSupported() {
      return true;
    }
    static Events = { ERROR: 'hlsError', MANIFEST_PARSED: 'hlsManifestParsed' };
    destroyed = false;
    errorHandler?: (event: unknown, data: { fatal?: boolean }) => void;
    constructor() {
      hlsState.last = this;
    }
    loadSource() {}
    attachMedia() {}
    on(event: string, handler: (event: unknown, data: { fatal?: boolean }) => void) {
      if (event === 'hlsError') this.errorHandler = handler;
    }
    destroy() {
      this.destroyed = true;
    }
  }
  return { default: Hls };
});

function jsonResp(data: any, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const h264 = {
  id: 11,
  source_id: 1,
  filename: 'Direct.mp4',
  title: 'Direct Clip',
  path: 'C:\\Videos\\Direct.mp4',
  ext: 'mp4',
  size_bytes: 1000,
  duration: 180,
  width: 1280,
  height: 720,
  video_codec: 'h264',
  audio_codec: 'aac',
  res_bucket: '720p',
  thumbnail_rel: 'thumbs/direct.jpg',
  thumbnail_locked: false,
  thumbnail_search_exhausted: false,
  playback_position_sec: 0,
  has_still: false,
  has_sheet: false,
  watched: false,
  rating: null,
  primary_actress_id: null,
  primary_actress_name: null,
  primary_actress_locked: false,
  tags: [],
  added_at: 1,
  updated_at: 1,
};

const hevc = {
  ...h264,
  id: 12,
  filename: 'Hevc.mp4',
  title: 'HEVC Clip',
  path: 'C:\\Videos\\Hevc.mp4',
  video_codec: 'hevc',
};

function mockCatalogue(videos: any[], extra?: (url: string, init?: RequestInit) => Response | null) {
  const bodies: any[] = [];
  const revoked: string[] = [];
  vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const url = String(input);
    const custom = extra?.(url, init);
    if (custom) return custom;
    if (url.includes('/api/health')) {
      return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
    }
    if (url.includes('/api/sources')) return jsonResp({ sources: [] });
    if (url.includes('/api/collections')) return jsonResp({ collections: [] });
    if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
    if (url.includes('/stream-url')) {
      const body = JSON.parse(String(init?.body || '{}'));
      bodies.push(body);
      return jsonResp({
        stream_token: body.force_hls ? 'hls-tok' : 'direct-tok',
        direct_play_url: body.force_hls ? null : 'http://127.0.0.1:18421/api/stream/direct-tok/direct',
        share_original_url: 'http://127.0.0.1:18421/api/stream/direct-tok/original',
        master_m3u8_url: 'http://127.0.0.1:18421/api/stream/hls-tok/master.m3u8',
        codec: body.force_hls ? 'h264' : videos[0].video_codec,
        force_hls: Boolean(body.force_hls),
      });
    }
    if (url.includes('/revoke')) {
      revoked.push(url);
      return jsonResp({ revoked: true });
    }
    const detail = videos.find((video) => url.includes(`/api/videos/${video.id}`) && !url.includes('scrub'));
    if (detail) return jsonResp({ video: detail });
    if (url.includes('/api/videos')) {
      return jsonResp({
        profile: 'default', epoch: 1, page: 1, page_size: 48, total: videos.length, total_pages: 1,
        items: videos,
        facets: { formats: ['mp4'], keywords: [], actresses: [], pending_tag_count: 0 },
      });
    }
    if (url.includes('/api/actresses')) {
      return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [] });
    }
    return jsonResp({});
  });
  return { bodies, revoked };
}

describe('Audit regression fixes', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
    hlsState.last = null;
    window.history.pushState({}, '', '/');
  });

  it('falls back from a direct-play error to HLS and keeps the live position', async () => {
    const { bodies } = mockCatalogue([h264]);
    render(<App />);
    fireEvent.click(await screen.findByTitle('Play video'));
    const video = await screen.findByTestId('pc-video-player-video') as HTMLVideoElement;
    Object.defineProperty(video, 'duration', { configurable: true, value: 180 });
    video.currentTime = 42;
    fireEvent.loadedMetadata(video);
    fireEvent.error(video);
    await waitFor(() => expect(bodies.some((body) => body.force_hls === true)).toBe(true));
    const hlsVideo = await screen.findByTestId('pc-video-player-video') as HTMLVideoElement;
    Object.defineProperty(hlsVideo, 'duration', { configurable: true, value: 180 });
    fireEvent.loadedMetadata(hlsVideo);
    expect(hlsVideo.currentTime).toBe(42);
    expect(screen.getByTestId('pc-hls-note')).toBeInTheDocument();
  });

  it('destroys HLS and revokes the stream token after a fatal HLS error', async () => {
    const { revoked } = mockCatalogue([hevc]);
    render(<App />);
    fireEvent.click(await screen.findByTitle('Play video'));
    await waitFor(() => expect(screen.getByTestId('pc-hls-note')).toBeInTheDocument());
    await waitFor(() => expect(hlsState.last?.errorHandler).toBeTruthy());
    hlsState.last!.errorHandler?.({}, { fatal: true });
    await waitFor(() => expect(screen.getByTestId('pc-video-player')).toHaveAttribute('data-playback-mode', 'failed'));
    expect(hlsState.last?.destroyed).toBe(true);
    await waitFor(() => expect(revoked.some((url) => url.includes('/revoke'))).toBe(true));
  });

  it('clears a stale Videos selection after search changes and after a batch action', async () => {
    mockCatalogue([h264], (url, init) => {
      if (url.includes('/api/videos/bulk') && init?.method === 'POST') {
        return jsonResp({ action: 'mark_watched', updated: 1, video_ids: [11] });
      }
      return null;
    });
    render(<App />);
    expect(await screen.findByText('Direct Clip')).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('Select Direct Clip'));
    expect(await screen.findByTestId('batch-action-bar')).toBeInTheDocument();
    fireEvent.change(screen.getByTestId('catalogue-search-input'), { target: { value: 'Direct' } });
    await waitFor(() => expect(screen.queryByTestId('batch-action-bar')).not.toBeInTheDocument());

    fireEvent.change(screen.getByTestId('catalogue-search-input'), { target: { value: '' } });
    expect(await screen.findByText('Direct Clip')).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('Select Direct Clip'));
    const batch = await screen.findByTestId('batch-action-bar');
    const markWatched = Array.from(batch.querySelectorAll('button')).find((btn) => btn.textContent === 'Mark watched');
    fireEvent.click(markWatched!);
    await waitFor(() => expect(screen.queryByTestId('batch-action-bar')).not.toBeInTheDocument());
  });

  it('keeps moving focus while an arrow key is held, but fires other shortcuts once', async () => {
    Element.prototype.scrollIntoView ??= () => {}; // jsdom does not implement it
    const items = [11, 12, 13].map((id) => ({ ...h264, id, title: `Clip ${id}` }));
    mockCatalogue(items);
    render(<App />);
    expect(await screen.findByText('Clip 13')).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'ArrowRight' });
    await waitFor(() => expect(screen.getByTestId('video-card-12')).toHaveClass('is-focused'));
    fireEvent.keyDown(window, { key: 'ArrowRight', repeat: true });
    await waitFor(() => expect(screen.getByTestId('video-card-13')).toHaveClass('is-focused'));
    fireEvent.keyDown(window, { key: 'Enter', repeat: true });
    expect(screen.queryByTestId('video-quick-drawer')).not.toBeInTheDocument();
  });

  it('ignores catalogue shortcuts while the quick-view drawer is open', async () => {
    const patches: any[] = [];
    mockCatalogue([h264], (url, init) => {
      if (url.includes('/api/videos/11') && init?.method === 'PATCH') {
        patches.push(JSON.parse(String(init.body)));
        return jsonResp({ video: h264 });
      }
      return null;
    });
    render(<App />);
    expect(await screen.findByText('Direct Clip')).toBeInTheDocument();
    (screen.getByTestId('catalogue-search-input') as HTMLInputElement).blur();
    fireEvent.keyDown(window, { key: 'Enter' });
    expect(await screen.findByTestId('video-quick-drawer')).toBeInTheDocument();
    fireEvent.keyDown(window, { key: ' ' });
    fireEvent.keyDown(window, { key: '1' });
    expect(screen.queryByTestId('pc-video-player')).not.toBeInTheDocument();
    expect(patches).toEqual([]);
    fireEvent.keyDown(window, { key: 'Escape' });
    await waitFor(() => expect(screen.queryByTestId('video-quick-drawer')).not.toBeInTheDocument());
  });
});
