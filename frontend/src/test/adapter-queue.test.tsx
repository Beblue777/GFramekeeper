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

describe('Adapter, queue, and prototype UI', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
  });

  it('hydrates new grouping settings without PUT, then retrain/reset and queue controls work', async () => {
    const putCalls: string[] = [];
    const posts: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/ai/settings') && init?.method === 'PUT') {
        putCalls.push(String(init.body));
        return jsonResp({ settings: { enable_body_cues: false } });
      }
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/ai/analysis/preview')) {
        return jsonResp({ scope: 'all', video_count: 0, previously_analyzed_count: 4, ready: true, model_name: 'CLIP' });
      }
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
            enable_body_cues: true,
            enable_grouping_adapter: true,
            enable_multi_prototypes: true,
            enable_incremental_grouping: true,
            enable_face_scan_queue: true,
            enable_hwaccel_frames: true,
            enable_gpu_batching: true,
            clustering_mode: 'legacy_pairwise',
          },
          packs: [],
          downloads: {},
          hardware: { gpus: [], system_ram_total_mb: 16000, model_disk_free_mb: 100000, recommendation_note: '', setup_profiles: [] },
        });
      }
      if (url.includes('/api/grouping/adapter/retrain') && init?.method === 'POST') {
        posts.push('retrain');
        return jsonResp({ adapter: {
          active: true, spaces: {
            adaface: {
              same_labels: 7, diff_labels: 8, active: true, training_pairs: 12, validation_pairs: 3,
              validation_same: 1, validation_diff: 2, held_out_false_merges_baseline: 1,
              held_out_false_merges_adapter: 0, held_out_true_pairs_baseline: 1, held_out_true_pairs_adapter: 1,
            },
            sface: { same_labels: 3, diff_labels: 4, active: false, reason: 'Need more examples' },
          },
        } });
      }
      if (url.includes('/api/grouping/adapter/reset') && init?.method === 'POST') {
        posts.push('reset');
        return jsonResp({ adapter: { active: false, reason: 'Adapter reset' } });
      }
      if (url.includes('/api/faces/scan-queue/pause') && init?.method === 'POST') {
        posts.push('pause');
        return jsonResp({ paused: true, items: [] });
      }
      if (url.includes('/api/faces/scan-queue/resume') && init?.method === 'POST') {
        posts.push('resume');
        return jsonResp({ paused: false, items: [] });
      }
      if (url.includes('/api/actresses/7')) {
        return jsonResp({
          actress: { id: 7, name: 'Jane', display_name: 'Jane', is_named: true, is_favorite: false, cover_asset_rel: null, cover_source: 'scan', cover_locked: false, video_count: 1, aliases: [] },
          videos: [],
          portrait_candidates: [],
          anchor_faces: [],
          merge_provenance: [],
          prototypes: [{ proto_index: 0, crop_asset_rel: 'crops/a.jpg' }, { proto_index: 1, crop_asset_rel: 'crops/b.jpg' }],
        });
      }
      if (url.includes('/api/actresses')) {
        return jsonResp({
          profile: 'default', epoch: 1, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [{ id: 7, name: 'Jane', display_name: 'Jane', is_named: true, is_favorite: false, cover_asset_rel: null, cover_source: 'scan', cover_locked: false, video_count: 1, aliases: [] }],
        });
      }
      return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], pending_tag_count: 0 } });
    });

    render(<App />);
    fireEvent.click(await screen.findByText('AI Settings'));
    fireEvent.click(await screen.findByTestId('ai-settings-tab-tagging'));
    expect(screen.getByTestId('tagging-guide')).toHaveTextContent('Full Scan and Analyze');
    expect(screen.getByTestId('tagging-guide')).toHaveTextContent('Face Scan in Actresses');
    await waitFor(() => expect(screen.getByTestId('preview-analysis-btn')).toBeEnabled());
    fireEvent.click(screen.getByTestId('preview-analysis-btn'));
    expect(await screen.findByTestId('analysis-preview-box')).toHaveTextContent('No videos to tag');
    fireEvent.click(await screen.findByTestId('ai-settings-tab-faces'));
    expect(await screen.findByTestId('ai-body-cues-toggle')).toBeInTheDocument();
    expect(screen.getByTestId('ai-incremental-toggle')).toBeInTheDocument();
    expect(putCalls.length).toBe(0);
    fireEvent.click(screen.getByTestId('ai-adapter-retrain'));
    await waitFor(() => expect(posts).toContain('retrain'));
    const status = screen.getByTestId('ai-adapter-status');
    await waitFor(() => expect(status).toHaveTextContent('AdaFace · 7 Same · 8 Different'));
    expect(status).toHaveTextContent('Passed validation');
    expect(status).toHaveTextContent('False matches 1 → 0 of 2');
    expect(status).toHaveTextContent('Correct matches 1 → 1 of 1');
    expect(status).toHaveTextContent('SFace · 3 Same · 4 Different');
    expect(status).toHaveTextContent('Need more examples');
    fireEvent.click(screen.getByTestId('ai-adapter-reset'));
    await waitFor(() => expect(posts).toContain('reset'));

    fireEvent.click(screen.getByText('Job Status'));
    fireEvent.click(await screen.findByTestId('face-scan-queue-pause'));
    await waitFor(() => expect(posts).toContain('pause'));
    fireEvent.click(screen.getByTestId('face-scan-queue-resume'));
    await waitFor(() => expect(posts).toContain('resume'));

    fireEvent.click(screen.getByRole('button', { name: /Actresses/i }));
    fireEvent.click(await screen.findByText('Jane'));
    expect(await screen.findByTestId('actress-prototypes')).toHaveTextContent('Profile 1');
  });
});
