import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { ActressesView } from '../components/ActressesView';
import { AISettingsView } from '../components/AISettingsView';
import { clearAllClientCaches } from '../api/cache';

function jsonResp(data: any, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('Full-stack audit round 7 regressions', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
  });

  it('closes bulk confirm dialog on Escape without closing the review panel and refreshes gallery on bulk same_person', async () => {
    let galleryLoads = 0;
    let bulkCalls = 0;
    let queue = [
      {
        id: 77,
        actress_a: 1,
        actress_b: 2,
        name_a: 'G1',
        name_b: 'G2',
        named_a: false,
        named_b: false,
        videos_a: 1,
        videos_b: 1,
        score: 0.65,
        reason: 'near_strong_merge',
        reason_label: 'Close match',
        crop_a: null,
        crop_b: null,
        crops_a: [],
        crops_b: [],
        revision: 'r1',
      },
    ];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/actresses/online-lookup/status')) {
        return jsonResp({ enabled: false, has_api_key: false, enable_incremental_grouping: false });
      }
      if (url.includes('/api/actresses/suggested-merges/bulk-resolve') && init?.method === 'POST') {
        bulkCalls += 1;
        queue = [];
        return jsonResp({ resolved: 1 });
      }
      if (url.includes('/api/actresses/suggested-merges')) {
        return jsonResp({ count: queue.length, pending_total: queue.length, skipped_total: 0, page: 1, total_pages: 1, items: queue });
      }
      if (url.includes('/api/grouping/review/stats')) {
        return jsonResp({ new_labels: 0, retrain_hint: 6, weekly_corrections: 0 });
      }
      if (url.includes('/api/actresses?')) {
        galleryLoads += 1;
        return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [] });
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
        selectedActressId={null}
        onSelectActress={() => {}}
        onOpenVideo={() => {}}
      />,
    );

    fireEvent.click(await screen.findByTestId('review-suggested-merges'));
    await screen.findByTestId('bulk-accept-same');
    fireEvent.click(screen.getByTestId('bulk-accept-same'));
    expect(await screen.findByTestId('bulk-confirm-dialog')).toBeInTheDocument();

    // Pressing Escape closes the bulk confirm dialog ONLY — review panel stays open!
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByTestId('bulk-confirm-dialog')).not.toBeInTheDocument();
    expect(screen.getByTestId('suggested-merge-review')).toBeInTheDocument();

    // Re-open and confirm bulk same_person -> gallery must refresh!
    const beforeLoads = galleryLoads;
    fireEvent.click(screen.getByTestId('bulk-accept-same'));
    fireEvent.click(await screen.findByRole('button', { name: 'Confirm' }));
    await waitFor(() => expect(bulkCalls).toBe(1));
    await waitFor(() => expect(galleryLoads).toBeGreaterThan(beforeLoads));
  });

  it('ignores out-of-order saveSettings responses in AISettingsView', async () => {
    const baseSettings = {
      model_folder: 'D:\\Models',
      selected_tagger: 'clip-vit-b32',
      combine_adult_with_clip: true,
      review_mode: 'selective',
      use_vision_for_faces: false,
      prefer_gpu: true,
      face_ensemble_enabled: true,
      filter_male_costars: true,
      hide_male_costar_groups: false,
      enable_rotated_face_detection: true,
      enable_temporal_tracklets: true,
      enable_asnorm_graph_clustering: true,
      enable_folder_assisted_grouping: true,
      clustering_mode: 'legacy_pairwise',
      prefer_512d_backbone: true,
      enable_body_cues: true,
      enable_grouping_adapter: true,
      enable_multi_prototypes: true,
      enable_incremental_grouping: false,
      enable_face_scan_queue: true,
      enable_hwaccel_frames: true,
      enable_gpu_batching: true,
      auto_check_model_updates: true,
      last_model_update_check_at: null,
    };
    const payload = (overrides: Record<string, any> = {}) => ({
      settings: { ...baseSettings, ...overrides },
      default_model_folder: 'D:\\Models',
      installed_models_bytes: 0,
      vision_runtime_available: true,
      packs: [],
      downloads: {},
      hardware: { gpus: [], max_vram_mb: 0 },
      active_readiness: { ready: true, model_name: 'CLIP', review_mode: 'selective', reasons: [] },
      updates_available_count: 0,
      auto_check_due: false,
    });

    let resolveFirst!: (resp: Response) => void;
    let putCount = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/ai/settings') && (!init?.method || init.method === 'GET')) {
        return jsonResp(payload());
      }
      if (url.includes('/api/ai/settings') && init?.method === 'PUT') {
        putCount += 1;
        if (putCount === 1) {
          return new Promise<Response>((res) => { resolveFirst = res; });
        }
        return jsonResp(payload({ enable_folder_assisted_grouping: true }));
      }
      if (url.includes('/api/grouping/adapter')) {
        return jsonResp({ adapter: { active: false } });
      }
      return jsonResp({});
    });

    render(<AISettingsView profile="default" epoch={1} sources={[]} downloadUpdates={{}} />);
    fireEvent.click(await screen.findByTestId('ai-settings-tab-faces'));
    const toggle = await screen.findByTestId('ai-folder-assisted-toggle') as HTMLInputElement;
    expect(toggle.checked).toBe(true);

    // Saves are serialized: the second toggle waits for the first PUT to finish.
    fireEvent.click(toggle);
    fireEvent.click(toggle);
    await waitFor(() => expect(putCount).toBe(1));
    resolveFirst(jsonResp(payload({ enable_folder_assisted_grouping: false })));
    await waitFor(() => expect(putCount).toBe(2));
    await waitFor(() => expect(toggle.checked).toBe(true));
  });
});
