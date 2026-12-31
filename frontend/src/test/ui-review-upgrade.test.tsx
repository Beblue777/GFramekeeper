import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { ActressesView } from '../components/ActressesView';
import { clearAllClientCaches } from '../api/cache';

function jsonResp(data: any, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const viewProps = {
  profile: 'default' as const,
  epoch: 1,
  sources: [],
  refreshToken: 0,
  page: 1,
  pageSize: 48 as const,
  favoritesOnly: false,
  searchQuery: '',
  onPageChange: () => {},
  onPageSizeChange: () => {},
  onFavoritesOnlyChange: () => {},
  onSearchQueryChange: () => {},
  onOpenVideo: () => {},
};

describe('Close-match compare, undo, outlier sort, and flag actions', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
  });

  it('shows pose-matched compare crops, queue position, undo, and Not sure', async () => {
    const resolveCalls: any[] = [];
    const undoCalls: any[] = [];
    let queue = [
      {
        id: 55,
        revision: 'rev-1',
        actress_a: 1,
        actress_b: 2,
        name_a: 'Group 1',
        name_b: 'Group 2',
        videos_a: 2,
        videos_b: 1,
        score: 0.545,
        uncertainty: 0.99,
        reason: 'near_centroid',
        reason_label: 'The group averages look alike',
        crop_a: 'crops/a1.jpg',
        crop_b: 'crops/b1.jpg',
        crops_a: ['crops/a1.jpg', 'crops/a2.jpg'],
        crops_b: ['crops/b1.jpg', 'crops/b2.jpg'],
        compare_pairs: [
          { crop_a: 'crops/a1.jpg', crop_b: 'crops/b1.jpg' },
          { crop_a: 'crops/a2.jpg', crop_b: 'crops/b2.jpg' },
        ],
      },
    ];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/actresses/online-lookup/status')) {
        return jsonResp({ enabled: false, has_api_key: false, enable_incremental_grouping: false });
      }
      if (url.includes('/api/grouping/review/history')) {
        return jsonResp({ items: [{ id: 9, kind: 'same', created_at: 1, reversed: false }], new_labels: 2, label_counter_text: '2 new labels', wrong_merge_corrections_this_week: 1, videos_auto_assigned: 8, videos_corrected: 2, retrain_recommended: false });
      }
      if (url.includes('/api/grouping/review/stats')) {
        return jsonResp({ new_labels: 2, label_counter_text: '2 new labels', wrong_merge_corrections_this_week: 1, videos_auto_assigned: 8, videos_corrected: 2, retrain_recommended: false });
      }
      if (url.includes('/api/grouping/review/undo') && init?.method === 'POST') {
        undoCalls.push(JSON.parse(String(init.body)));
        return jsonResp({ undone: true, history_id: 9 });
      }
      if (url.includes('/api/actresses/suggested-merges/55/resolve') && init?.method === 'POST') {
        resolveCalls.push(JSON.parse(String(init.body)));
        queue = [];
        return jsonResp({ id: 55, action: 'same_person', status: 'same', history_id: 9 });
      }
      if (url.includes('/api/actresses/suggested-merges')) {
        return jsonResp({ count: queue.length, total: queue.length, pending_total: queue.length, skipped_total: 0, page: 1, pages: 1, items: queue });
      }
      if (url.includes('/api/actresses')) {
        return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [] });
      }
      return jsonResp({});
    });

    render(<ActressesView {...viewProps} selectedActressId={null} onSelectActress={() => {}} />);
    fireEvent.click(await screen.findByTestId('review-suggested-merges'));
    expect(await screen.findByTestId('review-pose-compare')).toBeInTheDocument();
    expect(screen.getByText('The group averages look alike')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Not sure' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Partly the same' })).toBeInTheDocument();
    expect(await screen.findByTestId('review-learning-stats')).toHaveTextContent('2 new labels');

    fireEvent.click(screen.getByRole('button', { name: 'Same person' }));
    await waitFor(() => expect(resolveCalls).toHaveLength(1));
    expect(resolveCalls[0].expected_revision).toBe('rev-1');
    fireEvent.click(await screen.findByTestId('undo-review-decision'));
    await waitFor(() => expect(undoCalls).toHaveLength(1));
  });

  it('sorts outliers first, flags a face, and guards X/M/N while typing', async () => {
    const flagCalls: any[] = [];
    const videos = [
      {
        id: 101, source_id: 1, path: 'a.mp4', filename: 'a.mp4', title: 'Strong match', ext: 'mp4',
        size_bytes: 1, duration: 200, res_bucket: '1080p', watched: false, rating: null,
        primary_actress_id: 10, primary_actress_name: 'Alice', thumbnail_rel: null, has_still: false, has_sheet: false,
        analyzed_models_used: [], tags: [], centroid_sim: 0.82, is_outlier: false,
        group_rule_label: 'Linked by visual', match_score: 0.82, matched_crop: 'crops/a.jpg',
        faces: [{ observation_id: 501, actress_id: 10, crop_asset_rel: 'crops/a.jpg' }],
      },
      {
        id: 102, source_id: 1, path: 'b.mp4', filename: 'b.mp4', title: 'Weak match', ext: 'mp4',
        size_bytes: 1, duration: 200, res_bucket: '1080p', watched: false, rating: null,
        primary_actress_id: 10, primary_actress_name: 'Alice', thumbnail_rel: null, has_still: false, has_sheet: false,
        analyzed_models_used: [], tags: [], centroid_sim: 0.31, is_outlier: true,
        group_rule_label: 'Linked by visual', match_score: 0.31, matched_crop: 'crops/b.jpg',
        faces: [{ observation_id: 502, actress_id: 10, crop_asset_rel: 'crops/b.jpg' }],
      },
    ];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/actresses/online-lookup/status')) {
        return jsonResp({ enabled: false, has_api_key: false, enable_incremental_grouping: false });
      }
      if (url.includes('/api/actresses/suggested-merges')) {
        return jsonResp({ count: 0, items: [], pending_total: 0, skipped_total: 0 });
      }
      if (url.includes('/api/grouping/review/')) {
        return jsonResp({ items: [], new_labels: 0, label_counter_text: '0 new labels', wrong_merge_corrections_this_week: 0, videos_auto_assigned: 2, videos_corrected: 0, retrain_recommended: false });
      }
      if (url.includes('/faces/502/flag') && init?.method === 'POST') {
        flagCalls.push(JSON.parse(String(init.body)));
        return jsonResp({ history_id: 4, also_likely_wrong: [{ video_id: 101, title: 'Strong match', score: 0.61 }], label_counter_text: '1 new label' });
      }
      if (url.includes('/videos/flag') && init?.method === 'POST') {
        flagCalls.push(JSON.parse(String(init.body)));
        return jsonResp({ history_id: 5, also_likely_wrong: [], label_counter_text: '1 new label' });
      }
      if (url.includes('/move-targets')) {
        return jsonResp({ items: [{ actress_id: 11, name: 'Bella', score: 0.77 }] });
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

    render(<ActressesView {...viewProps} selectedActressId={10} onSelectActress={() => {}} />);
    expect(await screen.findByTestId('group-why-102')).toHaveTextContent('Linked by visual');
    fireEvent.click(screen.getByTestId('toggle-outlier-first'));
    const titles = screen.getAllByText(/match$/i).map((node) => node.textContent);
    expect(titles[0]).toMatch(/Weak match/);

    fireEvent.click(screen.getByTestId('face-crop-502'));
    expect(await screen.findByTestId('actress-flag-panel')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('flag-not-this-person'));
    await waitFor(() => expect(flagCalls).toHaveLength(1));
    expect(await screen.findByTestId('also-likely-wrong-panel')).toBeInTheDocument();

    const input = document.createElement('input');
    document.body.appendChild(input);
    input.focus();
    fireEvent.keyDown(input, { key: 'x' });
    expect(flagCalls).toHaveLength(1);
    input.remove();
  });
});
