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
  sheet_path: 'sheets/42.jpg',
  sheet_preview_rel: 'sheets/42-preview.jpg',
  sheet_meta: null,
  analyzed_model_id: null,
  analyzed_models_used: [],
  tags: [],
  added_at: 1,
  updated_at: 1,
};

describe('Videos tab catalogue UX', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
    window.history.pushState({}, '', '/');
  });

  function mockCatalogue() {
    let watched = false;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const { pathname, searchParams } = new URL(String(input), 'http://localhost');
      if (pathname === '/api/health') return jsonResp({ pc_session: { profile: 'default', epoch: 1 } });
      if (pathname === '/api/videos/42' && init?.method === 'PATCH') {
        watched = JSON.parse(String(init.body)).watched;
        return jsonResp({ ok: true });
      }
      if (pathname === '/api/videos') {
        const items = [
          { ...sampleVideo, watched, has_sheet: false, sheet_preview_rel: null, sheet_path: null },
          { ...sampleVideo, id: 43, title: 'Second clip' },
          { ...sampleVideo, id: 44, title: 'Third clip' },
        ].filter((v) => searchParams.get('watched') !== 'unwatched' || !v.watched);
        return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: items.length, total_pages: 1,
          items, facets: { formats: [], keywords: [], actresses: [], pending_tag_count: 0 } });
      }
      return jsonResp({ sources: [], jobs: [], collections: [] });
    });
  }

  it('uses the full preview when there is no sheet and keeps the chosen sort after filtering', async () => {
    mockCatalogue();
    render(<App />);
    const card = await screen.findByTestId('video-card-42');
    expect(card.querySelector('.video-card-still-btn')).toBeNull();
    expect(card.querySelector('.video-card-media')).toHaveClass('is-single');
    fireEvent.change(screen.getByLabelText('Sort by'), { target: { value: 'name' } });
    fireEvent.click(screen.getByTestId('continue-watching-toggle'));
    expect(screen.getByLabelText('Sort by')).toHaveValue('continue_watching');
    fireEvent.click(screen.getByTestId('continue-watching-toggle'));
    expect(screen.getByLabelText('Sort by')).toHaveValue('name');
    fireEvent.click(screen.getByRole('button', { name: 'Unwatched' }));
    const first = await screen.findByTestId('video-card-42');
    fireEvent.click(screen.getByLabelText('Select Sample Clip'));
    fireEvent.click(first.querySelector('button[aria-label="Mark watched"]')!);
    await waitFor(() => expect(screen.getByTestId('filter-result-count')).toHaveTextContent('2 results'));
    expect(screen.queryByTestId('video-card-42')).toBeNull();
    expect(screen.queryByTestId('batch-action-bar')).toBeNull();
    fireEvent.click(screen.getByText('Clear all'));
    expect(screen.getByLabelText('Sort by')).toHaveValue('name');
    expect(await screen.findByText('Sample Clip')).toBeInTheDocument();
  });

  it('keeps Ctrl+A local to the page and supports removing a range with Shift', async () => {
    mockCatalogue();
    render(<App />);
    await screen.findByText('Third clip');
    fireEvent.keyDown(screen.getByLabelText('Search videos'), { key: 'a', ctrlKey: true });
    expect(screen.queryByTestId('batch-action-bar')).toBeNull();
    fireEvent.keyDown(window, { key: 'a', ctrlKey: true });
    expect(screen.getByTestId('batch-action-bar')).toHaveTextContent('3 selected');
    fireEvent.click(screen.getByLabelText('Select Sample Clip'));
    fireEvent.click(screen.getByLabelText('Select Third clip'), { shiftKey: true });
    expect(screen.queryByTestId('batch-action-bar')).toBeNull();
    fireEvent.click(screen.getByLabelText('Select all on page'));
    fireEvent.click(screen.getByLabelText('Clear selection'));
    expect(screen.queryByTestId('batch-action-bar')).toBeNull();
  });

  it('shows result count, multi-select bar, card actions, and quick view', async () => {
    const bulkBodies: any[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ version: '1.0.9', pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [{ id: 1, path: 'C:\\Lib', name: 'Lib', status: 'online', video_count: 1 }] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/scrub-frames')) {
        return jsonResp({ video_id: 42, frames: [{ asset_rel: 'thumbs/main.jpg', kind: 'thumbnail' }, { asset_rel: 'thumbs/b.jpg', kind: 'face' }] });
      }
      if (url.includes('/api/videos/bulk') && init?.method === 'POST') {
        bulkBodies.push(JSON.parse(String(init.body)));
        return jsonResp({ action: bulkBodies[0].action, updated: 1, video_ids: [42] });
      }
      if (url.includes('/api/videos/42') && !url.includes('scrub')) {
        return jsonResp({ video: { ...sampleVideo, thumbnail_candidates: [], sidecars: [], cast_matches: [], rejected_tags: [] } });
      }
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'default', epoch: 1, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [sampleVideo],
          facets: { formats: ['mp4'], keywords: [], actresses: [{ id: 7, display_name: 'Jane', video_count: 1 }], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    render(<App />);
    expect(await screen.findByText('Sample Clip')).toBeInTheDocument();
    expect(screen.getByTestId('sort-control')).toBeInTheDocument();
    expect(screen.getByTestId('video-hover-actions-42')).toBeInTheDocument();

    fireEvent.change(screen.getByTestId('catalogue-search-input'), { target: { value: 'Sample' } });
    await waitFor(() => expect(screen.getByTestId('filter-result-count')).toHaveTextContent('1 result'));
    expect(await screen.findByText('Sample Clip')).toBeInTheDocument();

    fireEvent.click(screen.getByLabelText('Select Sample Clip'));
    expect(await screen.findByTestId('batch-action-bar')).toBeInTheDocument();
    const batch = screen.getByTestId('batch-action-bar');
    const markWatched = Array.from(batch.querySelectorAll('button')).find((btn) => btn.textContent === 'Mark watched');
    expect(markWatched).toBeTruthy();
    fireEvent.click(markWatched!);
    await waitFor(() => expect(bulkBodies.some((body) => body.action === 'mark_watched')).toBe(true));

    (screen.getByTestId('catalogue-search-input') as HTMLInputElement).blur();
    fireEvent.keyDown(window, { key: 'Enter' });
    expect(await screen.findByTestId('video-quick-drawer')).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Escape' });
    await waitFor(() => expect(screen.queryByTestId('video-quick-drawer')).not.toBeInTheDocument());
  });
});

describe('Actress suggested merge review', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
    window.history.pushState({}, '', '/');
  });

  it('opens the review queue and resolves a pair', async () => {
    const resolves: any[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/actresses/suggested-merges/') && init?.method === 'POST') {
        resolves.push(JSON.parse(String(init.body)));
        return jsonResp({ status: 'skipped' });
      }
      if (url.includes('/api/actresses/suggested-merges')) {
        return jsonResp({
          count: 1,
          items: [{
            id: 3, actress_a: 1, actress_b: 2, name_a: 'Jane', name_b: 'Ann',
            videos_a: 2, videos_b: 1, score: 0.57, reason: 'near_strong_merge', crop_a: null, crop_b: null,
          }],
        });
      }
      if (url.includes('/api/actresses')) {
        return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [] });
      }
      if (url.includes('/api/videos')) {
        return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], actresses: [], pending_tag_count: 0 } });
      }
      return jsonResp({});
    });

    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: /Actresses/i }));
    expect(await screen.findByTestId('review-suggested-merges')).toHaveTextContent('Review close matches (1)');
    fireEvent.click(screen.getByTestId('review-suggested-merges'));
    expect(await screen.findByTestId('suggested-merge-review')).toBeInTheDocument();
    expect(screen.getByText('Jane')).toBeInTheDocument();
    fireEvent.keyDown(screen.getByTestId('suggested-merge-card'), { key: 'ArrowRight' });
    fireEvent.keyDown(screen.getByTestId('suggested-merge-card'), { key: 'ArrowLeft' });
    expect(resolves).toEqual([]);
    fireEvent.click(screen.getByRole('button', { name: 'Not sure yet' }));
    await waitFor(() => expect(resolves).toEqual([{ action: 'skip', expected_pair: [1, 2] }]));
  });
});

describe('Actress split, outliers, and provenance', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
    window.history.pushState({}, '', '/');
  });

  it('shows split preview, outlier badges, provenance, and separate action', async () => {
    const posts: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/actresses/suggested-merges')) return jsonResp({ count: 0, items: [] });
      if (url.includes('/split-preview')) {
        return jsonResp({
          actress_id: 7,
          can_split: true,
          clusters: [
            { video_ids: [42], video_count: 1, intra_similarity: 1, sample_crops: [], contains_locked: false, contains_cover: true, keep_primary: true, label: 'Keep as this actress' },
            { video_ids: [43], video_count: 1, intra_similarity: 1, sample_crops: [], contains_locked: false, contains_cover: false, keep_primary: false, label: 'Split group 1' },
          ],
        });
      }
      if (url.includes('/split') && init?.method === 'POST') {
        posts.push('split');
        return jsonResp({ actress_id: 7, created: [{ actress_id: 8, video_ids: [43], video_count: 1 }] });
      }
      if (url.includes('/separate') && init?.method === 'POST') {
        posts.push('separate');
        return jsonResp({ video_id: 43, new_actress_id: 9 });
      }
      if (url.match(/\/api\/actresses\/7$/)) {
        return jsonResp({
          actress: { id: 7, name: 'Jane', display_name: 'Jane', is_named: true, is_favorite: false, cover_asset_rel: null, cover_source: 'scan', cover_locked: false, video_count: 2, aliases: [] },
          videos: [
            { ...sampleVideo, id: 42, title: 'Jane A', centroid_sim: 0.81, is_outlier: false },
            { ...sampleVideo, id: 43, title: 'Wrong clip', centroid_sim: 0.31, is_outlier: true },
          ],
          portrait_candidates: [],
          anchor_faces: [],
          merge_provenance: [{ winner_id: 7, absorbed_id: 8, rule: 'folder_assisted', score: 0.57, max_sim: 0.58, anchor_sim: 0.51, consensus_sim: 0.55, created_at: 1 }],
        });
      }
      if (url.includes('/api/actresses')) {
        return jsonResp({
          profile: 'default', epoch: 1, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [{ id: 7, name: 'Jane', display_name: 'Jane', is_named: true, is_favorite: false, cover_asset_rel: null, cover_source: 'scan', cover_locked: false, video_count: 2, aliases: [] }],
        });
      }
      if (url.includes('/api/videos')) {
        return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], actresses: [], pending_tag_count: 0 } });
      }
      return jsonResp({});
    });

    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: /Actresses/i }));
    fireEvent.click(await screen.findByText('Jane'));
    expect(await screen.findByTestId('merge-provenance')).toHaveTextContent('folder assisted');
    expect(screen.getByTestId('centroid-sim-43')).toHaveTextContent('Outlier');
    fireEvent.click(screen.getByTestId('separate-video-43'));
    await waitFor(() => expect(posts).toContain('separate'));
    fireEvent.click(screen.getByTestId('split-actress'));
    expect(await screen.findByTestId('split-actress-preview')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('confirm-split-actress'));
    await waitFor(() => expect(posts).toContain('split'));
  });
});
