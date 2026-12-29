import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { SheetViewerWindow } from '../components/SheetViewerWindow';
import { VideoDetailView } from '../components/VideoDetailView';
import { VideoQuickDrawer } from '../components/VideoQuickDrawer';
import { VideoHoverThumb, clearScrubCache } from '../components/VideoHoverThumb';
import { JobStatusView } from '../components/JobStatusView';
import App from '../App';
import { clearAllClientCaches } from '../api/cache';
import { setClientSession } from '../api/client';

function jsonResp(data: any, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const sampleVideo = {
  id: 55,
  source_id: 1,
  path: 'C:\\Lib\\Sample55.mp4',
  filename: 'Sample55.mp4',
  title: 'Sample 55',
  ext: 'mp4',
  size_bytes: 2048,
  duration: 240,
  width: 1280,
  height: 720,
  res_bucket: '720p',
  watched: false,
  rating: null,
  primary_actress_id: null,
  primary_actress_name: null,
  primary_actress_locked: false,
  thumbnail_rel: 'thumbs/55.jpg',
  thumbnail_locked: false,
  thumbnail_search_exhausted: false,
  playback_position_sec: 0,
  has_still: false,
  still_kind: null,
  still_path: null,
  has_sheet: true,
  sheet_path: 'sheets/55.jpg',
  sheet_preview_rel: 'sheets/55-prev.jpg',
  sheet_meta: null,
  analyzed_model_id: null,
  analyzed_models_used: [],
  tags: [],
  added_at: 1,
  updated_at: 1,
};

describe('UI Audit Round 5 optimizations & fixes', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
    window.localStorage.clear();
    window.history.pushState({}, '', '/');
  });

  it('SheetViewerWindow clears imgSrc and renders Retry button on image decode error', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      return new Response(new Blob(['fake-jpeg'], { type: 'image/jpeg' }), {
        status: 200,
        headers: { 'Content-Type': 'image/jpeg' },
      });
    });
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    URL.createObjectURL = vi.fn(() => 'blob:mock-sheet');
    URL.revokeObjectURL = vi.fn();

    try {
      const { unmount } = render(<SheetViewerWindow videoId={55} title="Sample 55" profile="default" epoch={1} />);
      const img = await screen.findByAltText('Screenshot sheet for Sample 55');
      fireEvent.error(img);
      expect(await screen.findByText(/Could not load screenshot sheet/i)).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /Retry/i })).toBeInTheDocument();
      unmount();
    } finally {
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
    }
  });

  it('DetailSheetImage keeps full-resolution image mounted when preview fails first', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/videos/55')) {
        return jsonResp({
          video: {
            ...sampleVideo,
            thumbnail_candidates: [],
            sidecars: [],
            cast_matches: [],
            rejected_tags: [],
          },
        });
      }
      if (url.includes('/api/actresses')) {
        return jsonResp({ items: [], total: 0, page: 1, page_size: 100, total_pages: 1 });
      }
      return jsonResp({});
    });

    const { container } = render(
      <VideoDetailView
        videoId={55}
        profile="default"
        epoch={1}
        onBack={vi.fn()}
        onOpenActress={vi.fn()}
        onOpenSheetInline={vi.fn()}
        onRequestDelete={vi.fn()}
        onMutated={vi.fn()}
      />,
    );

    const fullImg = await screen.findByTestId('detail-sheet-image');
    const previewImg = container.querySelector('.sheet-detail-preview') as HTMLImageElement;
    expect(previewImg).toBeTruthy();

    fireEvent.error(previewImg);
    // Full-res image must remain mounted even though preview errored
    expect(screen.getByTestId('detail-sheet-image')).toBe(fullImg);
    expect(screen.queryByText(/Could not load screenshot sheet preview/i)).not.toBeInTheDocument();

    Object.defineProperty(fullImg, 'naturalWidth', { configurable: true, value: 1920 });
    fireEvent.load(fullImg);
    await waitFor(() => expect(screen.getByTestId('detail-sheet-image')).toHaveAttribute('data-sheet-resolution', 'full'));
  });

  it('VideoQuickDrawer ignores stale patch response when videoId changes', async () => {
    let resolveFirstPatch!: (r: Response) => void;
    const secondVideo = { ...sampleVideo, id: 56, title: 'Video 56' };

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/videos/55') && init?.method === 'PATCH') {
        return new Promise<Response>((resolve) => { resolveFirstPatch = resolve; });
      }
      if (url.includes('/api/videos/55')) {
        return jsonResp({ video: { ...sampleVideo, thumbnail_candidates: [], sidecars: [], cast_matches: [], rejected_tags: [] } });
      }
      if (url.includes('/api/videos/56')) {
        return jsonResp({ video: { ...secondVideo, thumbnail_candidates: [], sidecars: [], cast_matches: [], rejected_tags: [] } });
      }
      return jsonResp({});
    });

    const onMutated = vi.fn();
    const { rerender } = render(
      <VideoQuickDrawer videoId={55} profile="default" onClose={vi.fn()} onExpand={vi.fn()} onPlay={vi.fn()} onMutated={onMutated} />,
    );
    expect(await screen.findByText('Sample 55')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Mark watched' }));

    rerender(
      <VideoQuickDrawer videoId={56} profile="default" onClose={vi.fn()} onExpand={vi.fn()} onPlay={vi.fn()} onMutated={onMutated} />,
    );
    expect(await screen.findByText('Video 56')).toBeInTheDocument();

    resolveFirstPatch(jsonResp({ ok: true }));
    await waitFor(() => {
      expect(screen.getByText('Video 56')).toBeInTheDocument();
      expect(screen.queryByText('Sample 55')).not.toBeInTheDocument();
    });
    expect(onMutated).not.toHaveBeenCalled();
  });

  it('App does not hijack Enter/Space on focused buttons and closes VideoPlayerModal on Super User lock', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'superuser', epoch: 2, superuser_initialized: true, superuser_unlocked: true } });
      }
      if (url.includes('/api/profile/lock')) {
        return jsonResp({ profile: 'default', epoch: 3, superuser_initialized: true, superuser_unlocked: false });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/stream-url')) {
        return jsonResp({ stream_token: 'tok-su', direct_play_url: 'http://127.0.0.1:18421/api/stream/tok-su/direct', codec: 'h264', force_hls: false });
      }
      if (url.includes('/progress') || url.includes('/revoke')) return jsonResp({ ok: true });
      if (url.includes('/api/videos/55')) return jsonResp({ video: sampleVideo });
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'superuser', epoch: 2, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [sampleVideo],
          facets: { formats: ['mp4'], keywords: [], actresses: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    render(<App />);
    expect(await screen.findByText('Sample 55')).toBeInTheDocument();

    // Pressing Enter/Space while focused on a button must NOT open Quick View or Player
    const lockBtn = await screen.findByTestId('lock-superuser-btn');
    lockBtn.focus();
    fireEvent.keyDown(lockBtn, { key: 'Enter' });
    fireEvent.keyDown(lockBtn, { key: ' ' });
    expect(screen.queryByTestId('video-quick-drawer')).not.toBeInTheDocument();
    expect(screen.queryByTestId('pc-video-player')).not.toBeInTheDocument();

    // Open player in Super User, then lock -> player MUST close immediately
    fireEvent.click(screen.getByTitle('Play video'));
    expect(await screen.findByTestId('pc-video-player')).toBeInTheDocument();
    fireEvent.click(lockBtn);
    await waitFor(() => expect(screen.queryByTestId('pc-video-player')).not.toBeInTheDocument());
  });

  it('VideoPlayerModal never writes playback progress onto the newly switched profile on lock', async () => {
    const playbackWrites: Array<{ url: string; profile: string | null }> = [];
    setClientSession('superuser', 2);

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'superuser', epoch: 2, superuser_initialized: true, superuser_unlocked: true } });
      }
      if (url.includes('/api/profile/lock')) {
        return jsonResp({ profile: 'default', epoch: 3, superuser_initialized: true, superuser_unlocked: false });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/stream-url')) {
        return jsonResp({ stream_token: 'tok-su', direct_play_url: 'http://127.0.0.1:18421/api/stream/tok-su/direct', codec: 'h264', force_hls: false });
      }
      if (url.includes('/playback') && init?.method === 'PUT') {
        const headers = new Headers(init.headers);
        playbackWrites.push({ url, profile: headers.get('X-Framekeep-Profile') });
        return jsonResp({ ok: true });
      }
      if (url.includes('/revoke')) return jsonResp({ ok: true });
      if (url.includes('/api/videos/55')) return jsonResp({ video: sampleVideo });
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'superuser', epoch: 2, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [sampleVideo],
          facets: { formats: ['mp4'], keywords: [], actresses: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    render(<App />);
    expect(await screen.findByText('Sample 55')).toBeInTheDocument();
    fireEvent.click(screen.getByTitle('Play video'));
    const videoEl = await screen.findByTestId('pc-video-player-video') as HTMLVideoElement;
    Object.defineProperty(videoEl, 'duration', { configurable: true, value: 240 });
    videoEl.currentTime = 60;
    fireEvent.play(videoEl);

    fireEvent.click(await screen.findByTestId('lock-superuser-btn'));
    await waitFor(() => expect(screen.queryByTestId('pc-video-player')).not.toBeInTheDocument());
    expect(playbackWrites.some((w) => w.profile === 'default')).toBe(false);
  });

  it('JobStatusView surfaces errors on failed Face Scan queue action without unhandled rejection', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/faces/scan-queue/pause')) {
        return jsonResp({ detail: 'Queue locked by server' }, 409);
      }
      return jsonResp({});
    });

    render(<JobStatusView profile="default" jobs={[]} onRefresh={vi.fn()} />);
    fireEvent.click(screen.getByTestId('face-scan-queue-pause'));
    expect(await screen.findByText(/Queue locked by server/i)).toBeInTheDocument();
  });

  it('VideoHoverThumb does not repopulate scrubCache after clearScrubCache()', async () => {
    let resolveFirst!: (r: Response) => void;
    let calls = 0;
    clearScrubCache();

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      if (String(input).includes('/scrub-frames')) {
        calls += 1;
        if (calls === 1) {
          return new Promise<Response>((resolve) => { resolveFirst = resolve; });
        }
        return jsonResp({ frames: [{ asset_rel: 'thumbs/fresh.jpg' }] });
      }
      return jsonResp({});
    });

    render(<VideoHoverThumb video={sampleVideo as any} profile="superuser" onOpen={vi.fn()} />);
    const btn = screen.getByTestId('video-scrub-55');
    fireEvent.mouseEnter(btn);
    expect(calls).toBe(1);

    clearScrubCache();
    resolveFirst(jsonResp({ frames: [{ asset_rel: 'thumbs/secret-su.jpg' }] }));
    await Promise.resolve();
    await Promise.resolve();

    // Hovering again must refetch instead of hitting stale superuser cache entry
    fireEvent.mouseEnter(btn);
    await waitFor(() => expect(calls).toBe(2));
  });
});
