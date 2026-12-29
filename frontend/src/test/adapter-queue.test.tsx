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
        return jsonResp({ adapter: { active: false, reason: 'Need at least 6 Same and 6 Different labels' } });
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
    fireEvent.click(await screen.findByTestId('ai-settings-tab-faces'));
    expect(await screen.findByTestId('ai-body-cues-toggle')).toBeInTheDocument();
    expect(screen.getByTestId('ai-incremental-toggle')).toBeInTheDocument();
    expect(putCalls.length).toBe(0);
    fireEvent.click(screen.getByTestId('ai-adapter-retrain'));
    await waitFor(() => expect(posts).toContain('retrain'));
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
