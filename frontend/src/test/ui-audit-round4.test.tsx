import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { VideoHoverThumb, clearScrubCache } from '../components/VideoHoverThumb';
import { VideoDetailView } from '../components/VideoDetailView';
import { ActressesView } from '../components/ActressesView';
import { clearAllClientCaches } from '../api/cache';

function jsonResp(data: any, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const baseVideo = {
  id: 101,
  source_id: 1,
  path: 'C:\\Media\\Clip.mp4',
  filename: 'Clip.mp4',
  title: 'Test Clip',
  ext: 'mp4',
  size_bytes: 2048000,
  duration: 240,
  width: 1920,
  height: 1080,
  fps: 30,
  bitrate: 4000000,
  video_codec: 'h264',
  audio_codec: 'aac',
  res_bucket: '1080p',
  watched: false,
  rating: null,
  primary_actress_id: null,
  primary_actress_name: null,
  primary_actress_locked: false,
  thumbnail_rel: 'thumbs/v101-a.jpg',
  thumbnail_locked: false,
  thumbnail_search_exhausted: false,
  playback_position_sec: 0,
  has_still: false,
  still_kind: null,
  still_path: null,
  has_sheet: false,
  sheet_path: null,
  sheet_preview_rel: null,
  sheet_meta: null,
  analyzed_model_id: null,
  analyzed_models_used: [],
  tags: [],
  added_at: 1,
  updated_at: 10,
};

describe('UI Audit Round 4 regressions', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
    clearScrubCache();
    window.localStorage.clear();
  });

  it('VideoHoverThumb syncs when thumbnail_rel changes and isolates scrub cache by profile', async () => {
    const scrubCalls: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/scrub-frames')) {
        scrubCalls.push(url);
        return jsonResp({
          video_id: 101,
          frames: [{ asset_rel: 'thumbs/v101-a.jpg', kind: 'thumbnail' }],
        });
      }
      return jsonResp({});
    });

    const { rerender } = render(
      <VideoHoverThumb video={baseVideo as any} profile="default" onOpen={vi.fn()} />,
    );
    const img1 = await screen.findByAltText('Test Clip');
    expect(img1.getAttribute('src')).toContain('thumbs/v101-a.jpg');

    rerender(
      <VideoHoverThumb
        video={{ ...baseVideo, thumbnail_rel: 'thumbs/v101-b.jpg', updated_at: 11 } as any}
        profile="default"
        onOpen={vi.fn()}
      />,
    );
    await waitFor(() => {
      expect(screen.getByAltText('Test Clip').getAttribute('src')).toContain('thumbs/v101-b.jpg');
    });

    // Hover in default, then switch profile -> scrub cache key must be profile-isolated
    fireEvent.mouseEnter(screen.getByTestId('video-scrub-101'));
    await waitFor(() => expect(scrubCalls.length).toBe(1));

    rerender(
      <VideoHoverThumb
        video={{ ...baseVideo, thumbnail_rel: 'thumbs/v101-b.jpg', updated_at: 11 } as any}
        profile="superuser"
        onOpen={vi.fn()}
      />,
    );
    fireEvent.mouseEnter(screen.getByTestId('video-scrub-101'));
    await waitFor(() => expect(scrubCalls.length).toBe(2));
  });

  it('VideoDetailView shows Retry on load error and preserves forbidden element removal', async () => {
    let failFirst = true;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/videos/101')) {
        if (failFirst) {
          failFirst = false;
          return jsonResp({ detail: 'Simulated fetch failure' }, 500);
        }
        return jsonResp({
          video: {
            ...baseVideo,
            thumbnail_candidates: [],
            sidecars: [],
            cast_matches: [],
            rejected_tags: [],
          },
        });
      }
      if (url.includes('/api/actresses')) {
        return jsonResp({ items: [], total: 0, page: 1, page_size: 200, total_pages: 1 });
      }
      return jsonResp({});
    });

    render(
      <VideoDetailView
        videoId={101}
        profile="default"
        epoch={1}
        onBack={vi.fn()}
        onOpenActress={vi.fn()}
        onOpenSheetInline={vi.fn()}
        onRequestDelete={vi.fn()}
        onMutated={vi.fn()}
      />,
    );

    expect(await screen.findByText(/Simulated fetch failure/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByRole('heading', { name: 'Test Clip' })).toBeInTheDocument();
    expect(screen.getByTitle('Copy file path')).toBeInTheDocument();

    // Forbidden elements must stay absent
    expect(screen.queryByTestId('detail-still-compact-bar')).not.toBeInTheDocument();
    expect(screen.queryByTestId('detail-ai-cover-btn')).not.toBeInTheDocument();
    expect(screen.queryByText('Generate AI Cover')).not.toBeInTheDocument();
    expect(screen.queryByText('Folder Cover')).not.toBeInTheDocument();
  });

  it('VideoDetailView closes VideoPlayerModal on Escape without calling onBack', async () => {
    const onBack = vi.fn();
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/stream-url')) {
        return jsonResp({
          stream_token: 'tok-1',
          direct_play_url: 'http://127.0.0.1:18421/api/stream/tok-1/direct',
          codec: 'h264',
          force_hls: false,
        });
      }
      if (url.includes('/progress') || url.includes('/revoke')) {
        return jsonResp({ ok: true });
      }
      if (url.includes('/api/videos/101')) {
        return jsonResp({
          video: {
            ...baseVideo,
            thumbnail_candidates: [],
            sidecars: [],
            cast_matches: [],
            rejected_tags: [],
          },
        });
      }
      if (url.includes('/api/actresses')) {
        return jsonResp({ items: [], total: 0, page: 1, page_size: 200, total_pages: 1 });
      }
      return jsonResp({});
    });

    render(
      <VideoDetailView
        videoId={101}
        profile="default"
        epoch={1}
        onBack={onBack}
        onOpenActress={vi.fn()}
        onOpenSheetInline={vi.fn()}
        onRequestDelete={vi.fn()}
        onMutated={vi.fn()}
      />,
    );

    const playBtn = await screen.findByTestId('detail-play-btn');
    fireEvent.click(playBtn);
    expect(await screen.findByTestId('pc-video-player')).toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'Escape' });
    await waitFor(() => expect(screen.queryByTestId('pc-video-player')).not.toBeInTheDocument());
    expect(onBack).not.toHaveBeenCalled();
  });

  it('ActressesView supports Named/Sort filters, rename Cancel/Escape, merge confirmation, and resets splitPreview', async () => {
    const requestedUrls: string[] = [];
    const mergeCalls: any[] = [];
    const actressesList = [
      { id: 1, name: 'Alice', display_name: 'Alice', is_named: true, is_favorite: false, cover_asset_rel: null, cover_source: null, cover_locked: false, video_count: 5, aliases: [] },
      { id: 2, name: null, display_name: 'Person 2', is_named: false, is_favorite: false, cover_asset_rel: null, cover_source: null, cover_locked: false, video_count: 3, aliases: [] },
    ];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      requestedUrls.push(url);
      if (url.includes('/api/actresses/online-lookup/status')) {
        return jsonResp({ enabled: false, has_api_key: false });
      }
      if (url.includes('/api/ai/settings')) {
        return jsonResp({ settings: { enable_incremental_grouping: false } });
      }
      if (url.includes('/api/actresses/suggested-merges')) {
        return jsonResp({ items: [] });
      }
      if (url.includes('/api/actresses/merge') && init?.method === 'POST') {
        mergeCalls.push(JSON.parse(String(init.body)));
        return jsonResp({ ok: true });
      }
      if (url.includes('/split-preview')) {
        return jsonResp({
          can_split: true,
          clusters: [{ video_ids: [1, 2], video_count: 2, intra_similarity: 0.9, sample_crops: [], contains_locked: false, contains_cover: true, keep_primary: true, label: 'Keep' }],
        });
      }
      if (url.match(/\/api\/actresses\/1$/)) {
        return jsonResp({ actress: actressesList[0], videos: [], portrait_candidates: [], anchor_faces: [], prototypes: [] });
      }
      if (url.match(/\/api\/actresses\/2$/)) {
        return jsonResp({ actress: actressesList[1], videos: [], portrait_candidates: [], anchor_faces: [], prototypes: [] });
      }
      if (url.includes('/api/actresses?')) {
        return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 2, total_pages: 1, items: actressesList });
      }
      return jsonResp({});
    });

    const onSelectActress = vi.fn();
    const { rerender } = render(
      <ActressesView
        profile="default"
        epoch={1}
        sources={[]}
        refreshToken={0}
        page={1}
        pageSize={48}
        favoritesOnly={false}
        searchQuery=""
        onPageChange={vi.fn()}
        onPageSizeChange={vi.fn()}
        onFavoritesOnlyChange={vi.fn()}
        onSearchQueryChange={vi.fn()}
        selectedActressId={null}
        onSelectActress={onSelectActress}
        onOpenVideo={vi.fn()}
      />,
    );

    expect(await screen.findByText('Alice')).toBeInTheDocument();

    // Named & Sort filter query params
    fireEvent.change(screen.getByLabelText('Filter by named status'), { target: { value: 'unnamed' } });
    fireEvent.change(screen.getByLabelText('Sort actresses'), { target: { value: 'name' } });
    await waitFor(() => {
      expect(requestedUrls.some((u) => u.includes('named_filter=unnamed') && u.includes('sort_by=name'))).toBe(true);
    });

    // Gallery rename Cancel & Escape
    const renameButtons = screen.getAllByTitle('Rename actress');
    fireEvent.click(renameButtons[0]);
    const renameInput = screen.getByLabelText('Rename actress');
    fireEvent.keyDown(renameInput, { key: 'Escape' });
    expect(screen.queryByLabelText('Rename actress')).not.toBeInTheDocument();

    fireEvent.click(screen.getAllByTitle('Rename actress')[0]);
    fireEvent.click(screen.getByLabelText('Cancel rename'));
    expect(screen.queryByLabelText('Rename actress')).not.toBeInTheDocument();

    // Merge confirmation modal
    const selectMergeBtns = screen.getAllByRole('button', { name: 'Select to merge' });
    fireEvent.click(selectMergeBtns[0]);
    fireEvent.click(selectMergeBtns[1]);
    fireEvent.click(screen.getByRole('button', { name: /Merge selected \(2\/2\)/i }));
    expect(await screen.findByRole('heading', { name: 'Confirm actress merge' })).toBeInTheDocument();
    expect(mergeCalls.length).toBe(0);
    fireEvent.click(screen.getByRole('button', { name: 'Confirm merge' }));
    await waitFor(() => expect(mergeCalls).toEqual([{ winner_id: 1, absorbed_id: 2 }]));

    // splitPreview resets when switching selectedActressId
    rerender(
      <ActressesView
        profile="default"
        epoch={1}
        sources={[]}
        refreshToken={0}
        page={1}
        pageSize={48}
        favoritesOnly={false}
        searchQuery=""
        onPageChange={vi.fn()}
        onPageSizeChange={vi.fn()}
        onFavoritesOnlyChange={vi.fn()}
        onSearchQueryChange={vi.fn()}
        selectedActressId={1}
        onSelectActress={onSelectActress}
        onOpenVideo={vi.fn()}
      />,
    );
    fireEvent.click(await screen.findByTestId('split-actress'));
    expect(await screen.findByTestId('split-actress-preview')).toBeInTheDocument();

    rerender(
      <ActressesView
        profile="default"
        epoch={1}
        sources={[]}
        refreshToken={0}
        page={1}
        pageSize={48}
        favoritesOnly={false}
        searchQuery=""
        onPageChange={vi.fn()}
        onPageSizeChange={vi.fn()}
        onFavoritesOnlyChange={vi.fn()}
        onSearchQueryChange={vi.fn()}
        selectedActressId={2}
        onSelectActress={onSelectActress}
        onOpenVideo={vi.fn()}
      />,
    );
    await waitFor(() => expect(screen.queryByTestId('split-actress-preview')).not.toBeInTheDocument());
  });
});
