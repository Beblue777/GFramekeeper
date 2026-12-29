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

describe('Face Scan grouping upgrades UI', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
  });

  it('hydrates clustering mode without writing defaults, then labels pairs and applies or reverts thresholds', async () => {
    const putCalls: string[] = [];
    const posts: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/ai/settings') && init?.method === 'PUT') {
        putCalls.push(String(init.body));
        return jsonResp({
          settings: { clustering_mode: 'global_graph', prefer_512d_backbone: true, enable_folder_assisted_grouping: true },
        });
      }
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/ai/settings')) {
        return jsonResp({
          settings: {
            model_folder: 'D:\\Models',
            selected_tagger: 'clip-vit-b32',
            review_mode: 'selective',
            use_vision_for_faces: false,
            prefer_gpu: true,
            clustering_mode: 'legacy_pairwise',
            prefer_512d_backbone: true,
            enable_folder_assisted_grouping: true,
          },
          packs: [],
          downloads: {},
          hardware: { gpus: [], system_ram_total_mb: 16000, model_disk_free_mb: 100000, recommendation_note: '', setup_profiles: [] },
        });
      }
      if (url.includes('/api/grouping/calibration/pairs')) {
        return jsonResp({
          pairs: [{
            video_a: 1, video_b: 2, filename_a: 'a.mp4', filename_b: 'b.mp4',
            actress_a: 7, actress_b: 8, crop_a: 'crops/a.jpg', crop_b: 'crops/b.jpg', score: 0.51,
          }],
        });
      }
      if (url.includes('/api/grouping/calibration/label') && init?.method === 'POST') {
        posts.push('label');
        return jsonResp({ label: { label: 'same' } });
      }
      if (url.includes('/api/grouping/calibration/sweep') && init?.method === 'POST') {
        posts.push('sweep');
        return jsonResp({
          recommended: {
            precision: 1, recall: 0.5, f1: 0.67, false_merges: 0, missed_pairs: 1,
            thresholds: { strong_single_merge_cos: 0.64 },
          },
        });
      }
      if (url.includes('/api/grouping/calibration/apply') && init?.method === 'POST') {
        posts.push('apply');
        return jsonResp({ thresholds: { strong_single_merge_cos: 0.64 } });
      }
      if (url.includes('/api/grouping/calibration/revert') && init?.method === 'POST') {
        posts.push('revert');
        return jsonResp({ thresholds: { strong_single_merge_cos: 0.62 } });
      }
      return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], pending_tag_count: 0 } });
    });

    render(<App />);
    fireEvent.click(await screen.findByText('AI Settings'));
    fireEvent.click(await screen.findByTestId('ai-settings-tab-faces'));
    expect(await screen.findByTestId('ai-clustering-mode')).toBeInTheDocument();
    expect(screen.getByTestId('ai-clustering-legacy_pairwise')).toHaveAttribute('aria-checked', 'true');
    expect(screen.getByTestId('ai-clustering-legacy_pairwise')).toHaveClass('is-selected');
    expect(putCalls.length).toBe(0);

    fireEvent.click(screen.getByTestId('ai-clustering-global_graph'));
    await waitFor(() => expect(putCalls.some((body) => body.includes('global_graph'))).toBe(true));

    fireEvent.click(screen.getByTestId('ai-calibration-load'));
    expect(await screen.findByTestId('ai-calibration-pair')).toHaveTextContent('a.mp4');
    expect(screen.getByTestId('ai-calibration-crop-a')).toBeInTheDocument();
    expect(screen.getByTestId('ai-calibration-crop-b')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('ai-calibration-same'));
    await waitFor(() => expect(posts).toContain('label'));

    fireEvent.click(screen.getByTestId('ai-calibration-sweep'));
    expect(await screen.findByTestId('ai-calibration-metrics')).toHaveTextContent('False merges 0');
    fireEvent.click(screen.getByTestId('ai-calibration-apply'));
    await waitFor(() => expect(posts).toContain('apply'));
    expect(await screen.findByTestId('ai-calibration-notice')).toHaveTextContent('Recommended grouping thresholds applied.');
    fireEvent.click(screen.getByTestId('ai-calibration-revert'));
    await waitFor(() => expect(posts).toContain('revert'));
    expect(await screen.findByTestId('ai-calibration-notice')).toHaveTextContent('Grouping thresholds reverted to defaults.');
  });
});
