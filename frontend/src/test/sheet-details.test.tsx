import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import App from '../App';
import { clearAllClientCaches } from '../api/cache';

function jsonResp(data: any, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const sampleVideo = {
  id: 42,
  source_id: 1,
  path: 'C:\\Lib\\Sample.mp4',
  filename: 'Sample.mp4',
  title: 'Sample Clip',
  ext: 'mp4',
  size_bytes: 5000,
  duration: 200,
  width: 1280,
  height: 720,
  res_bucket: '720p',
  watched: false,
  rating: null,
  primary_actress_id: 7,
  primary_actress_name: 'Jane',
  primary_actress_locked: false,
  thumbnail_rel: 'thumbs/main.jpg',
  thumbnail_locked: false,
  thumbnail_search_exhausted: false,
  playback_position_sec: 0,
  has_still: false,
  still_kind: null,
  still_path: null,
  has_sheet: true,
  sheet_path: 'cache/sheets/video_42_sheet.jpg',
  sheet_preview_rel: 'cache/sheet_previews/video_42_sheet_preview.jpg',
  sheet_meta: { panel_count: 8, interval_sec: 90, cols: 3, rows: 3, total_w: 1952, total_h: 1234 },
  analyzed_model_id: null,
  analyzed_models_used: [],
  tags: [],
  added_at: 1,
  updated_at: 1,
};

describe('Video Details Screenshot Sheet resolution', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
    window.history.pushState({}, '', '/');
  });

  it('keeps grid sheets on the preview and loads the full sheet in Video Details', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ version: '1.0.8', pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [{ id: 1, path: 'C:\\Lib', name: 'Lib', status: 'online', video_count: 1 }] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/videos/42') && !url.includes('sheet-image') && !url.includes('scrub')) {
        return jsonResp({ video: { ...sampleVideo, thumbnail_candidates: [], sidecars: [], cast_matches: [], rejected_tags: [] } });
      }
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'default', epoch: 1, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [sampleVideo],
          facets: { formats: ['mp4'], keywords: [], actresses: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    const { container } = render(<App />);
    expect(await screen.findByText('Sample Clip')).toBeInTheDocument();

    const gridSheet = container.querySelector('.is-sheet-preview') as HTMLImageElement | null;
    expect(gridSheet).toBeTruthy();
    expect(gridSheet?.getAttribute('src')).toContain('/api/assets/default/cache/sheet_previews/video_42_sheet_preview.jpg');

    fireEvent.click(screen.getByText('Sample Clip'));
    await waitFor(() => expect(screen.getByTestId('detail-sheet-card')).toBeInTheDocument());

    const detailImg = screen.getByTestId('detail-sheet-image') as HTMLImageElement;
    expect(detailImg.getAttribute('src')).toContain('/api/videos/42/sheet-image?');
    expect(detailImg.getAttribute('src')).not.toContain('preview=1');
    expect(screen.getByTestId('detail-open-sheet-btn')).toBeInTheDocument();

    const previewImg = screen.getByTestId('detail-sheet-card').querySelector('.sheet-detail-preview') as HTMLImageElement | null;
    expect(previewImg?.getAttribute('src')).toContain('/api/assets/default/cache/sheet_previews/video_42_sheet_preview.jpg');
  });
});
