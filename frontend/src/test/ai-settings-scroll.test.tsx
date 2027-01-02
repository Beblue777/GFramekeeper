import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { AISettingsView } from '../components/AISettingsView';
import { clearAllClientCaches } from '../api/cache';

function jsonResp(data: any, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('AI Settings scrolling & floating toast behavior', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
  });

  it('renders notices in a fixed toast region outside .content-scroll and resets scroll on sub-tab change', async () => {
    const settingsPayload = {
      settings: {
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
      },
      default_model_folder: 'D:\\Models',
      installed_models_bytes: 1024,
      vision_runtime_available: true,
      packs: [
        {
          id: 'clip-vit-b32',
          name: 'CLIP ViT-B/32',
          family: 'tagger',
          tagger_category: 'general',
          purpose: 'Scene tagging',
          ready: true,
          state: 'Ready',
          total_download_bytes: 1024,
          approx_disk_mb: 100,
          approx_vram_mb: 512,
          license_name: 'MIT',
          is_included: true,
          source_location: 'bundled',
          can_uninstall: false,
          update_available: false,
        },
      ],
      downloads: {},
      hardware: { gpus: [], max_vram_mb: 0, recommended_pack: 'clip-vit-b32', recommended_review_mode: 'selective' },
      active_readiness: { ready: true, model_name: 'CLIP ViT-B/32', review_mode: 'selective', reasons: [] },
      updates_available_count: 0,
      auto_check_due: false,
    };

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/ai/settings') && (!init?.method || init.method === 'GET')) {
        return jsonResp(settingsPayload);
      }
      if (url.includes('/api/ai/settings') && init?.method === 'PUT') {
        const patch = JSON.parse(String(init.body));
        return jsonResp({
          ...settingsPayload,
          settings: { ...settingsPayload.settings, ...patch },
        });
      }
      if (url.includes('/api/grouping/adapter')) {
        return jsonResp({ adapter: { active: false, reason: 'No training results yet' } });
      }
      return jsonResp({});
    });

    const { container } = render(
      <AISettingsView profile="default" epoch={1} sources={[]} downloadUpdates={{}} />,
    );

    const shell = await screen.findByTestId('ai-settings-shell');
    const scrollEl = container.querySelector('.content-scroll') as HTMLDivElement;
    expect(shell).toBeInTheDocument();
    expect(scrollEl).toBeInTheDocument();

    const scrollToSpy = vi.fn();
    scrollEl.scrollTo = scrollToSpy;

    fireEvent.click(screen.getByTestId('ai-settings-tab-faces'));
    await waitFor(() => expect(scrollToSpy).toHaveBeenCalledWith({ top: 0 }));

    fireEvent.click(screen.getByTestId('ai-folder-assisted-toggle'));
    const toastRegion = await screen.findByTestId('ai-toast-region');
    expect(toastRegion).toHaveTextContent('AI settings saved.');
    expect(scrollEl.contains(toastRegion)).toBe(false);

    fireEvent.click(screen.getByRole('button', { name: 'Dismiss message' }));
    expect(screen.queryByTestId('ai-toast-region')).not.toBeInTheDocument();
  });
});
