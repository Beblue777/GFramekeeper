import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import { ActressesView } from '../components/ActressesView';
import { clearAllClientCaches } from '../api/cache';

function jsonResp(data: any, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('Actress multi-select removal & close-match review UX', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
  });

  it('supports selecting outliers, batch removing them, and shows the learning banner CTA', async () => {
    const batchCalls: any[] = [];
    const autoGroupCalls: string[] = [];

    const makeVideo = (id: number, title: string, isOutlier: boolean) => ({
      id,
      source_id: 1,
      path: `D:\\Lib\\${title}.mp4`,
      filename: `${title}.mp4`,
      title,
      ext: 'mp4',
      size_bytes: 1000,
      duration: 300,
      res_bucket: '1080p',
      watched: false,
      rating: null,
      primary_actress_id: 10,
      primary_actress_name: 'Alice',
      thumbnail_rel: null,
      has_still: false,
      has_sheet: false,
      analyzed_models_used: [],
      tags: [],
      centroid_sim: isOutlier ? 0.31 : 0.78,
      is_outlier: isOutlier,
    });

    let videos = [
      makeVideo(101, 'alice_good', false),
      makeVideo(102, 'wrong_one', true),
      makeVideo(103, 'wrong_two', true),
    ];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/actresses/online-lookup/status')) {
        return jsonResp({ enabled: false, has_api_key: false, enable_incremental_grouping: false });
      }
      if (url.includes('/api/actresses/suggested-merges')) {
        return jsonResp({ count: 0, items: [] });
      }
      if (url.includes('/api/actresses/10/videos/separate-batch') && init?.method === 'POST') {
        const body = JSON.parse(String(init.body));
        batchCalls.push(body);
        const rm = new Set<number>(body.video_ids);
        videos = videos.filter((v) => !rm.has(v.id));
        return jsonResp({ actress_id: 10, removed_count: rm.size, learning_recorded: true });
      }
      if (url.includes('/api/faces/auto-group') && init?.method === 'POST') {
        autoGroupCalls.push(url);
        return jsonResp({ job_id: 'j1' });
      }
      if (url.match(/\/api\/actresses\/10$/)) {
        return jsonResp({
          actress: { id: 10, name: 'Alice', display_name: 'Alice', is_named: true, is_favorite: false, aliases: [], video_count: videos.length },
          videos,
          portrait_candidates: [],
          anchor_faces: [],
        });
      }
      if (url.includes('/api/actresses')) {
        return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 1, total_pages: 1, items: [] });
      }
      return jsonResp({});
    });

    render(
      <ActressesView
        profile="default"
        epoch={1}
        sources={[]}
        refreshToken={0}
        page={1}
        pageSize={48}
        favoritesOnly={false}
        searchQuery=""
        onPageChange={() => {}}
        onPageSizeChange={() => {}}
        onFavoritesOnlyChange={() => {}}
        onSearchQueryChange={() => {}}
        selectedActressId={10}
        onSelectActress={() => {}}
        onOpenVideo={() => {}}
      />
    );

    const selectOutliersBtn = await screen.findByTestId('select-outlier-actress-videos');
    fireEvent.click(selectOutliersBtn);

    expect(await screen.findByTestId('actress-batch-action-bar')).toHaveTextContent('2 videos selected');
    fireEvent.click(screen.getByTestId('batch-remove-from-actress'));

    await waitFor(() => expect(batchCalls).toHaveLength(1));
    expect(batchCalls[0].video_ids).toEqual([102, 103]);

    const banner = await screen.findByTestId('learning-notice-banner');
    expect(banner).toHaveTextContent('Removed 2 videos from this actress');
    fireEvent.click(screen.getByTestId('run-auto-group-after-remove'));
    await waitFor(() => expect(autoGroupCalls).toHaveLength(1));
  });

  it('reloads close matches after resolve, ignores Space on buttons, swaps extra crops, and shows completion CTA', async () => {
    const actions: string[] = [];
    let queue = [
      {
        id: 55,
        actress_a: 1,
        actress_b: 2,
        name_a: 'Group 1',
        name_b: 'Group 2',
        named_a: false,
        named_b: false,
        videos_a: 2,
        videos_b: 1,
        score: 0.59,
        reason: 'near_strong_merge',
        reason_label: 'Close match',
        crop_a: 'crops/a1.jpg',
        crop_b: 'crops/b1.jpg',
        crops_a: ['crops/a1.jpg', 'crops/a2.jpg'],
        crops_b: ['crops/b1.jpg'],
        crop_videos_a: {
          'crops/a1.jpg': { id: 201, filename: 'a.mp4', title: 'Video A' },
          'crops/a2.jpg': { id: 203, filename: 'alt.mp4', title: 'Alternate clip' },
        },
        video_a: { id: 201, filename: 'a.mp4', title: 'Video A' },
        video_b: { id: 202, filename: 'b.mp4', title: 'Video B' },
      },
    ];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/actresses/online-lookup/status')) {
        return jsonResp({ enabled: false, has_api_key: false, enable_incremental_grouping: false });
      }
      if (url.includes('/api/actresses/suggested-merges/55/resolve') && init?.method === 'POST') {
        const body = JSON.parse(String(init.body));
        actions.push(body.action);
        queue = [];
        return jsonResp({ id: 55, action: body.action, status: 'same' });
      }
      if (url.includes('/api/actresses/suggested-merges')) {
        return jsonResp({ count: queue.length, items: queue });
      }
      if (url.includes('/api/actresses')) {
        return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [] });
      }
      return jsonResp({});
    });

    renderReview();

    const openBtn = await screen.findByTestId('review-suggested-merges');
    fireEvent.click(openBtn);
    expect(await screen.findByTestId('suggested-merge-card')).toBeInTheDocument();

    // Extra crop click swaps preview image
    const cropBtn = await screen.findByTestId('review-crop-a-1');
    fireEvent.click(cropBtn);
    expect(screen.getByTestId('review-preview-a').getAttribute('src')).toContain('crops/a2.jpg');
    expect(screen.getByRole('button', { name: /Source · Alternate clip/ })).toBeInTheDocument();

    fireEvent.error(screen.getByTestId('review-preview-a'));
    expect(screen.getByTestId('review-preview-a').getAttribute('src')).toContain('crops/a1.jpg');

    // Pressing Space while focused on the "Same person" button must NOT trigger Skip!
    const sameBtn = screen.getByRole('button', { name: 'Same person' });
    sameBtn.focus();
    fireEvent.keyDown(sameBtn, { key: ' ' });
    expect(actions).toHaveLength(0);

    fireEvent.click(sameBtn);
    await waitFor(() => expect(actions).toEqual(['same_person']));
    expect(await screen.findByTestId('review-complete-summary')).toBeInTheDocument();
    expect(screen.getByTestId('review-complete-run-auto-group')).toBeInTheDocument();
  });

  it('requires a primary name choice and protects it from review shortcuts', async () => {
    const decisions: unknown[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/suggested-merges/33/resolve')) {
        decisions.push(JSON.parse(String(init?.body)));
        return jsonResp({ status: 'same' });
      }
      if (url.includes('/suggested-merges')) {
        return jsonResp({ items: decisions.length ? [] : [{
          id: 33, revision: 'current', actress_a: 4, actress_b: 5, name_a: 'Ada', name_b: 'Bea',
          named_a: true, named_b: true, videos_a: 1, videos_b: 2, score: 0.54, reason: 'near',
        }] });
      }
      return jsonResp({ items: [], total: 0, page: 1, total_pages: 1 });
    });
    renderReview();
    fireEvent.click(await screen.findByTestId('review-suggested-merges'));
    const card = await screen.findByTestId('suggested-merge-card');
    fireEvent.keyDown(card, { key: 's' });
    expect(await screen.findByRole('button', { name: 'Keep Ada' })).toBeInTheDocument();
    fireEvent.keyDown(card, { key: 'd' });
    fireEvent.keyDown(card, { key: 'Escape' });
    expect(decisions).toEqual([]);
    fireEvent.click(screen.getByRole('button', { name: 'Same person' }));
    fireEvent.click(screen.getByRole('button', { name: 'Keep Bea' }));
    await screen.findByTestId('review-complete-summary');
    expect(decisions).toEqual([{
      action: 'same_person', expected_pair: [4, 5], winner_id: 5, expected_revision: 'current',
    }]);
  });

  function renderReview() {
    render(
      <ActressesView
        profile="default"
        epoch={1}
        sources={[]}
        refreshToken={0}
        page={1}
        pageSize={48}
        favoritesOnly={false}
        searchQuery=""
        onPageChange={() => {}}
        onPageSizeChange={() => {}}
        onFavoritesOnlyChange={() => {}}
        onSearchQueryChange={() => {}}
        selectedActressId={null}
        onSelectActress={() => {}}
        onOpenVideo={() => {}}
      />
    );

  }

  it('blocks repeat decisions and retries a failed refresh without claiming completion', async () => {
    let posted = false;
    let offline = true;
    const decisions: unknown[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/suggested-merges/55/resolve')) {
        posted = true;
        decisions.push(JSON.parse(String(init?.body)));
        return jsonResp({ status: 'different' });
      }
      if (url.includes('/suggested-merges')) {
        if (posted && offline) return jsonResp({ detail: 'Offline' }, 503);
        return jsonResp({ total: posted ? 0 : 95, items: posted ? [] : [{
          id: 55, actress_a: 8, actress_b: 9, name_a: 'A', name_b: 'B', score: 0.55,
          videos_a: 1, videos_b: 2, reason: 'near_strong_merge',
        }] });
      }
      return jsonResp({ items: [], total: 0, total_pages: 1, page: 1, page_size: 48 });
    });
    renderReview();
    fireEvent.click(await screen.findByText('Review close matches (95)'));
    await screen.findByText('95 remaining');
    const btn = screen.getByRole('button', { name: 'Different people' });
    await waitFor(() => expect(btn).toBeEnabled());
    fireEvent.keyDown(window, { key: 'd', repeat: true });
    expect(decisions).toHaveLength(0);
    fireEvent.click(btn);
    const retry = await screen.findByText('Reload matches');
    expect(screen.queryByTestId('review-complete-summary')).toBeNull();
    offline = false;
    fireEvent.click(retry);
    expect(await screen.findByTestId('review-complete-summary')).toBeInTheDocument();
    expect(decisions).toEqual([{ action: 'different', expected_pair: [8, 9] }]);
  });

  it('browses later pages and restores a skipped pair without training', async () => {
    const actions: unknown[] = [];
    let restored = false;
    const item = (id: number) => ({
      id, actress_a: 4, actress_b: id, name_a: 'A', name_b: `Card ${id}`,
      videos_a: 1, videos_b: 2, score: 0.55, reason: 'near_strong_merge',
    });
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname.endsWith('/suggested-merges/23/resolve')) {
        actions.push(JSON.parse(String(init?.body)));
        restored = true;
        return jsonResp({ status: 'pending' });
      }
      if (url.pathname.endsWith('/suggested-merges')) {
        const skipped = url.searchParams.get('skipped') === 'true';
        const page = Number(url.searchParams.get('page') || 1);
        const items = skipped ? (restored ? [] : [item(23)]) : [item(page === 1 ? 11 : 22)];
        return jsonResp({ items, page, pages: skipped ? 1 : 2, pending_total: restored ? 3 : 2, skipped_total: restored ? 0 : 1 });
      }
      return jsonResp({ items: [], total: 0, total_pages: 1, page: 1, page_size: 48 });
    });
    renderReview();
    fireEvent.click(await screen.findByText('Review close matches (2)'));
    await screen.findByText('Card 11');
    const next = within(screen.getByTestId('suggested-merge-card')).getByRole('button', { name: 'Next' });
    await waitFor(() => expect(next).toBeEnabled());
    fireEvent.click(next);
    await screen.findByText('Card 22');
    fireEvent.keyDown(window, { key: 'ArrowLeft' });
    await screen.findByText('Card 11');
    fireEvent.click(screen.getByText('Skipped (1)'));
    await screen.findByText('Card 23');
    fireEvent.keyDown(window, { key: 'k' });
    expect(actions).toHaveLength(0);
    fireEvent.click(screen.getByText('Return to pending'));
    await screen.findByText('Pending (3)');
    expect(actions).toEqual([{ action: 'restore', expected_pair: [4, 23], from_skipped: true }]);
  });
});
