import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import App from '../App';
import { clearAllClientCaches, getCachedPage } from '../api/cache';

vi.mock('hls.js', () => {
  class Hls {
    static isSupported() {
      return true;
    }
    static Events = { ERROR: 'hlsError', MANIFEST_PARSED: 'hlsManifestParsed' };
    loadSource() {}
    attachMedia() {}
    on() {}
    destroy() {}
  }
  return { default: Hls };
});

function jsonResp(data: any, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('Framekeep Catalogue UI guarantees', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
    window.history.pushState({}, '', '/');
  });

  it('retires the standalone Tagging tab and renders core navigation cleanly', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/videos')) {
        return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], pending_tag_count: 0 } });
      }
      return jsonResp({});
    });

    render(<App />);
    await waitFor(() => expect(screen.getByText('AI Settings')).toBeInTheDocument());
    expect(screen.getByText('vHotpot')).toBeInTheDocument();
    expect(screen.getByText('Actresses')).toBeInTheDocument();
    expect(screen.getByText('Duplicates')).toBeInTheDocument();
    expect(screen.getByText('Companion Devices')).toBeInTheDocument();
    expect(screen.getByText('Job Status')).toBeInTheDocument();
    // Standalone Tagging tab MUST remain retired
    expect(screen.queryByRole('button', { name: /^Tagging$/i })).not.toBeInTheDocument();
  });

  it('prevents stale search responses from overwriting newer search results', async () => {
    const alphaStarted = vi.fn();
    let alphaPath = '';
    let resolveSlow!: (r: Response) => void;
    const slowPromise = new Promise<Response>((res) => { resolveSlow = res; });

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('q=alpha')) {
        alphaPath = url;
        alphaStarted();
        return slowPromise;
      }
      if (url.includes('q=beta')) {
        return jsonResp({
          profile: 'default', epoch: 1, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [{
            id: 2, source_id: 1, path: 'C:\\beta.mp4', filename: 'beta.mp4', title: 'Beta Result',
            ext: 'mp4', size_bytes: 1000, duration: 150, width: 1920, height: 1080, res_bucket: '1080p',
            watched: false, rating: null, primary_actress_id: null, primary_actress_name: null,
            primary_actress_locked: false, thumbnail_rel: null, thumbnail_locked: false,
            thumbnail_search_exhausted: false, has_still: false, still_kind: null, still_path: null,
            has_sheet: false, sheet_path: null, sheet_preview_rel: null, sheet_meta: null,
            analyzed_model_id: null, analyzed_models_used: [], tags: [], added_at: 1, updated_at: 1,
          }],
          facets: { formats: ['mp4'], keywords: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], pending_tag_count: 0 } });
    });

    render(<App />);
    const input = await screen.findByTestId('catalogue-search-input');
    fireEvent.change(input, { target: { value: 'alpha' } });
    await waitFor(() => expect(alphaStarted).toHaveBeenCalled());
    fireEvent.change(input, { target: { value: 'beta' } });

    await waitFor(() => expect(screen.getByText('Beta Result')).toBeInTheDocument());

    // Now resolve the earlier slow 'alpha' response — it MUST NOT replace 'Beta Result'!
    resolveSlow(jsonResp({
      profile: 'default', epoch: 1, page: 1, page_size: 48, total: 1, total_pages: 1,
      items: [{
        id: 1, source_id: 1, path: 'C:\\alpha.mp4', filename: 'alpha.mp4', title: 'Stale Alpha Result',
        ext: 'mp4', size_bytes: 1000, duration: 150, width: 1920, height: 1080, res_bucket: '1080p',
        watched: false, rating: null, primary_actress_id: null, primary_actress_name: null,
        primary_actress_locked: false, thumbnail_rel: null, thumbnail_locked: false,
        thumbnail_search_exhausted: false, has_still: false, still_kind: null, still_path: null,
        has_sheet: false, sheet_path: null, sheet_preview_rel: null, sheet_meta: null,
        analyzed_model_id: null, analyzed_models_used: [], tags: [], added_at: 1, updated_at: 1,
      }],
      facets: { formats: ['mp4'], keywords: [], pending_tag_count: 0 },
    }));

    await new Promise((r) => setTimeout(r, 40));
    expect(screen.getByText('Beta Result')).toBeInTheDocument();
    expect(screen.queryByText('Stale Alpha Result')).not.toBeInTheDocument();
    expect(getCachedPage('default', 1, alphaPath)).toBeNull();
  });

  it.each(['videos', 'actresses'])('retries a failed %s search without displaying unrelated results', async (list) => {
    const session = { profile: 'default', epoch: 1 };
    let attempts = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname === '/api/health') return jsonResp({ pc_session: session });
      if (url.pathname === '/api/' + list) {
        const term = url.searchParams.get('q');
        if (term === 'part_1' && ++attempts === 1) return jsonResp({ detail: 'Unavailable' }, 503);
        const name = term === 'part_1' ? 'Found result' : 'Previous result';
        const item = list === 'videos'
          ? { id: 1, title: name, filename: 'test.mp4', ext: 'mp4', res_bucket: 'sd' }
          : { id: 2, display_name: name, aliases: [], video_count: 1 };
        return jsonResp({ ...session, items: [item], total: 1, total_pages: 1 });
      }
      return jsonResp({ ...session, items: [], total: 0, total_pages: 1 });
    });

    render(<App />);
    if (list === 'actresses') fireEvent.click(screen.getByText('Actresses'));
    expect(await screen.findByText('Previous result')).toBeInTheDocument();
    const input = screen.getByRole('searchbox');
    fireEvent.change(input, { target: { value: 'part_1' } });
    expect(await screen.findByRole('alert')).toHaveTextContent(`Could not load ${list}`);
    expect(screen.queryByText('Previous result')).not.toBeInTheDocument();
    expect(screen.queryByText(/match right now/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByText('Found result')).toBeInTheDocument();
    expect(input).toHaveValue('part_1');
    expect(attempts).toBe(2);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('keeps the matching cached page on refresh failure, then revalidates on Retry', async () => {
    let revalidations = 0;
    const session = { profile: 'default', epoch: 1 };
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname === '/api/health') return jsonResp({ pc_session: session });
      if (url.pathname === '/api/actresses') {
        if (new Headers(init?.headers).get('If-None-Match') === '"page-1"') {
          if (++revalidations === 1) throw new TypeError('Network error');
          return new Response(null, { status: 304 });
        }
        const item = { id: 42, display_name: 'Cached name', aliases: [], video_count: 2 };
        const response = jsonResp({ ...session, items: [item], total: 1, total_pages: 1 });
        response.headers.set('ETag', '"page-1"');
        return response;
      }
      return jsonResp({ ...session, items: [], total: 0, total_pages: 1 });
    });

    render(<App />);
    await screen.findByText('No videos in this library yet');
    fireEvent.click(screen.getByText('Actresses'));
    await screen.findByText('Cached name');
    fireEvent.click(screen.getByText('Videos'));
    fireEvent.click(screen.getByText('Actresses'));
    expect(await screen.findByRole('alert')).toHaveTextContent('Showing cached results');
    expect(screen.getByText('Cached name')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    await waitFor(() => expect(revalidations).toBe(2));
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByText('Cached name')).toBeInTheDocument();
  });

  it('keeps catalogue page 2 intact and restores search and page on Back from video details', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/actresses')) return jsonResp({ items: [], total: 0, total_pages: 1 });
      if (url.includes('/api/videos/25')) {
        return jsonResp({
          video: {
            id: 25, source_id: 1, path: 'C:\\vid25.mp4', filename: 'vid25.mp4', title: 'Video 25 Page 2',
            ext: 'mp4', size_bytes: 5000, duration: 200, width: 1920, height: 1080, fps: 30, bitrate: 3000000,
            video_codec: 'h264', audio_codec: 'aac', res_bucket: '1080p', watched: false, rating: 'Best',
            primary_actress_id: null, primary_actress_name: null, primary_actress_locked: false,
            thumbnail_rel: null, thumbnail_locked: false, thumbnail_search_exhausted: false,
            has_still: false, still_kind: null, still_path: null, has_sheet: false, sheet_path: null,
            sheet_preview_rel: null, sheet_meta: null, analyzed_model_id: null, analyzed_models_used: [],
            tags: [], thumbnail_candidates: [], sidecars: [], cast_matches: [], rejected_tags: [], added_at: 1, updated_at: 1,
          },
        });
      }
      if (url.includes('/api/videos')) {
        const u = new URL('http://localhost' + url);
        const page = Number(u.searchParams.get('page') || '1');
        return jsonResp({
          profile: 'default', epoch: 1, page, page_size: 48, total: 120, total_pages: 3,
          items: [{
            id: page === 2 ? 25 : 1, source_id: 1, path: `C:\\vid${page}.mp4`, filename: `vid${page}.mp4`,
            title: page === 2 ? 'Video 25 Page 2' : 'Video 1 Page 1',
            ext: 'mp4', size_bytes: 5000, duration: 200, width: 1920, height: 1080, res_bucket: '1080p',
            watched: false, rating: null, primary_actress_id: null, primary_actress_name: null,
            primary_actress_locked: false, thumbnail_rel: null, thumbnail_locked: false,
            thumbnail_search_exhausted: false, has_still: false, still_kind: null, still_path: null,
            has_sheet: false, sheet_path: null, sheet_preview_rel: null, sheet_meta: null,
            analyzed_model_id: null, analyzed_models_used: [], tags: [], added_at: 1, updated_at: 1,
          }],
          facets: { formats: ['mp4'], keywords: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    render(<App />);
    await waitFor(() => expect(screen.getByTestId('video-page-indicator')).toHaveTextContent('Page 1 of 3'));
    fireEvent.click(screen.getByRole('button', { name: 'Next' }));
    await waitFor(() => expect(screen.getByTestId('video-page-indicator')).toHaveTextContent('Page 2 of 3'));
    await waitFor(() => expect(screen.getByText('Video 25 Page 2')).toBeInTheDocument());

    // Open video detail from page 2, then press Back -> MUST restore Page 2!
    fireEvent.click(screen.getByText('Video 25 Page 2'));
    await waitFor(() => expect(screen.getByTestId('reanalyze-tags-btn')).toBeInTheDocument());
    fireEvent.click(screen.getByTestId('detail-back-btn'));
    await waitFor(() => expect(screen.getByTestId('video-page-indicator')).toHaveTextContent('Page 2 of 3'));
  });

  it('initializes AI Settings from backend without prematurely writing defaults back', async () => {
    const putCalls: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/ai/settings') && init?.method === 'PUT') {
        putCalls.push(String(init.body));
      }
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/ai/settings')) {
        return jsonResp({
          profile: 'default',
          settings: {
            model_folder: 'D:\\CustomAIModels',
            selected_tagger: 'multi-model-vision',
            review_mode: 'selective',
            use_vision_for_faces: true,
            prefer_gpu: true,
          },
          hardware: { gpus: [{ name: 'NVIDIA GeForce RTX 5090', vram_total_mb: 32607, vram_free_mb: 29000 }], system_ram_total_mb: 65536, model_disk_free_mb: 500000, recommendation_note: 'RTX 5090 ready', setup_profiles: [] },
          packs: [
            { id: 'multi-model-vision', name: 'Multi-model Vision Review', version: '0.15.3', installed_version: '0.15.3', family: 'vision_review', tasks: ['vision_review'], purpose: '3-stage VLM', best_use_case: 'RTX 5090', license_name: 'Apache-2.0', bundled_eligible: false, approx_disk_mb: 17400, approx_vram_mb: 10500, approx_ram_mb: 16384, component_models: ['Qwen2.5-VL 7B', 'MiniCPM-V 4.5', 'Qwen3.5-9B'], ready: true, state: 'Ready', source_location: 'custom', update_available: false, missing_files: [], corrupt_files: [], total_download_bytes: 17000000000 },
          ],
          downloads: {},
          active_readiness: { model_id: 'multi-model-vision', model_name: 'Multi-model Vision Review', review_mode: 'selective', ready: true, state: 'Ready', reasons: [] },
        });
      }
      return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], pending_tag_count: 0 } });
    });

    render(<App />);
    fireEvent.click(await screen.findByText('AI Settings'));
    await waitFor(() => expect(screen.getByTestId('ai-tagger-select')).toHaveValue('multi-model-vision'));
    fireEvent.click(screen.getByTestId('ai-settings-tab-faces'));
    expect(screen.getByTestId('ai-folder-assisted-toggle')).toBeInTheDocument();
    expect(screen.getByTestId('ai-review-preset-selective')).toHaveAttribute('aria-checked', 'true');
    fireEvent.click(screen.getByTestId('ai-settings-tab-models'));
    expect(screen.getByTestId('ai-model-folder-input')).toHaveValue('D:\\CustomAIModels');
    // Must NEVER fire PUT during mount/hydration!
    expect(putCalls.length).toBe(0);
  });

  it('opens styled Save Collection modal instead of window.prompt and dismisses active filter chips', async () => {
    const postBodies: any[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ version: '0.26.0', pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/collections') && init?.method === 'POST') {
        postBodies.push(JSON.parse(String(init.body)));
        return jsonResp({ collection: { id: 1, name: postBodies[0].name, filters: postBodies[0].filters } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], actresses: [], pending_tag_count: 0 } });
    });

    render(<App />);
    const searchInput = await screen.findByTestId('catalogue-search-input');
    fireEvent.change(searchInput, { target: { value: 'fav' } });
    await waitFor(() => expect(screen.getByTestId('active-filter-chips')).toBeInTheDocument());

    fireEvent.click(screen.getByRole('button', { name: /Save collection/i }));
    const nameInput = await screen.findByTestId('collection-name-input');
    fireEvent.change(nameInput, { target: { value: 'My Favs' } });
    fireEvent.click(screen.getByTestId('save-collection-submit'));

    await waitFor(() => expect(postBodies.length).toBe(1));
    expect(postBodies[0].name).toBe('My Favs');
    expect(postBodies[0].filters.q).toBe('fav');

    // Clear active chip
    fireEvent.click(screen.getByRole('button', { name: /Clear all/i }));
    await waitFor(() => expect(screen.queryByTestId('active-filter-chips')).not.toBeInTheDocument());
  });

  it('switches Videos layout between Small, Medium, Large, and List and renders uncropped detail hero stage', async () => {
    localStorage.clear();
    const sampleVideo = {
      id: 42,
      source_id: 1,
      filename: 'Sample_Clip.mp4',
      title: 'Sample Clip',
      path: 'C:\\Videos\\Sample_Clip.mp4',
      ext: 'mp4',
      size_bytes: 50000000,
      duration: 320,
      width: 1920,
      height: 1080,
      fps: 30,
      bitrate: 3000000,
      video_codec: 'h264',
      audio_codec: 'aac',
      res_bucket: '1080p',
      thumbnail_rel: 'thumb_42.jpg',
      thumbnail_locked: false,
      thumbnail_search_exhausted: false,
      has_still: false,
      still_kind: null,
      still_path: null,
      sheet_preview_rel: null,
      sheet_path: 'sheet_42_full.jpg',
      has_sheet: true,
      sheet_meta: { panel_count: 6, interval_sec: 90, columns: 3, rows: 2 },
      watched: false,
      rating: null,
      primary_actress_id: 7,
      primary_actress_name: 'Jane Doe',
      primary_actress_locked: false,
      analyzed_model_id: null,
      analyzed_models_used: [],
      tags: [],
      thumbnail_candidates: [],
      sidecars: [],
      cast_matches: [],
      rejected_tags: [],
      added_at: 1,
      updated_at: 1,
    };

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ version: '0.26.0', pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/actresses')) return jsonResp({ items: [], total: 0, total_pages: 1 });
      if (url.includes('/api/videos/42')) {
        return jsonResp({ video: sampleVideo });
      }
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'default',
          epoch: 1,
          page: 1,
          page_size: 48,
          total: 1,
          total_pages: 1,
          items: [sampleVideo],
          facets: { formats: ['mp4'], keywords: ['demo'], actresses: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    const { container } = render(<App />);
    await screen.findByText('Sample Clip');

    // Default Medium Grid shows side-by-side fitted face thumbnail + cropped screenshot sheet
    const gridEl = container.querySelector('.video-grid');
    expect(gridEl).toBeTruthy();
    expect(gridEl?.classList.contains('grid-medium')).toBe(true);
    const sheetImg = container.querySelector('.is-sheet-preview') as HTMLImageElement | null;
    expect(sheetImg).toBeTruthy();
    expect(sheetImg?.getAttribute('src')).toContain('/api/videos/42/sheet-image?');
    expect(sheetImg?.getAttribute('src')).toContain('preview=1');

    // Switch to Small Grid
    fireEvent.click(screen.getByRole('button', { name: 'Small' }));
    expect(container.querySelector('.video-grid.grid-small')).toBeTruthy();

    // Switch to Large Grid
    fireEvent.click(screen.getByRole('button', { name: 'Large' }));
    expect(container.querySelector('.video-grid.grid-large')).toBeTruthy();

    // Switch to List view
    fireEvent.click(screen.getByRole('button', { name: 'List' }));
    expect(container.querySelector('.video-list-view')).toBeTruthy();

    // Switch back to Medium Grid and open Video Details to verify uncropped hero stage and sheet-only secondary media
    fireEvent.click(screen.getByRole('button', { name: 'Medium' }));
    fireEvent.click(screen.getByText('Sample Clip'));
    await waitFor(() => expect(container.querySelector('.detail-hero-stage')).toBeTruthy());
    expect(screen.getByTestId('detail-sheet-card')).toBeInTheDocument();
    expect(screen.getByText('Screenshot Sheet (Timeline Grid)')).toBeInTheDocument();
    expect(screen.queryByTestId('detail-still-compact-bar')).not.toBeInTheDocument();
    expect(screen.queryByTestId('detail-ai-cover-btn')).not.toBeInTheDocument();
    expect(screen.queryByText('Cover')).not.toBeInTheDocument();
    expect(screen.getByText(/Face Thumbnails/)).toBeInTheDocument();
  });

  it('opens the in-app player and offers resume from a saved watch position', async () => {
    const sampleVideo = {
      id: 42,
      source_id: 1,
      filename: 'Sample_Clip.mp4',
      title: 'Sample Clip',
      path: 'C:\\Videos\\Sample_Clip.mp4',
      ext: 'mp4',
      size_bytes: 50000000,
      duration: 320,
      width: 1920,
      height: 1080,
      fps: 30,
      bitrate: 3000000,
      video_codec: 'h264',
      audio_codec: 'aac',
      res_bucket: '1080p',
      thumbnail_rel: 'thumb_42.jpg',
      thumbnail_locked: false,
      thumbnail_search_exhausted: false,
      playback_position_sec: 45,
      has_still: false,
      still_kind: null,
      still_path: null,
      sheet_preview_rel: null,
      sheet_path: 'sheet_42_full.jpg',
      has_sheet: true,
      sheet_meta: { panel_count: 6, interval_sec: 90, columns: 3, rows: 2 },
      watched: false,
      rating: null,
      primary_actress_id: 7,
      primary_actress_name: 'Jane Doe',
      primary_actress_locked: false,
      analyzed_model_id: null,
      analyzed_models_used: [],
      tags: [],
      thumbnail_candidates: [],
      sidecars: [],
      cast_matches: [],
      rejected_tags: [],
      added_at: 1,
      updated_at: 1,
    };

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/stream-url')) {
        return jsonResp({
          stream_token: 'tok-42',
          direct_play_url: 'http://127.0.0.1:18421/api/stream/tok-42/direct',
          share_original_url: 'http://127.0.0.1:18421/api/stream/tok-42/original',
          master_m3u8_url: 'http://127.0.0.1:18421/api/stream/tok-42/master.m3u8',
        });
      }
      if (url.includes('/playback') && init?.method === 'PUT') {
        return jsonResp({ video_id: 42, playback_position_sec: 45 });
      }
      if (url.includes('/revoke')) return jsonResp({ ok: true });
      if (url.includes('/api/videos/42')) {
        return jsonResp({ video: sampleVideo });
      }
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'default',
          epoch: 1,
          page: 1,
          page_size: 48,
          total: 1,
          total_pages: 1,
          items: [sampleVideo],
          facets: { formats: ['mp4'], keywords: [], actresses: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    render(<App />);
    fireEvent.click(await screen.findByTitle('Resume at 0:45'));
    await waitFor(() => expect(screen.getByTestId('pc-video-player')).toBeInTheDocument());
    expect(screen.getByText('Resume at 0:45')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('pc-video-player-close'));
    await waitFor(() => expect(screen.queryByTestId('pc-video-player')).not.toBeInTheDocument());

    fireEvent.click(screen.getByText('Sample Clip'));
    await waitFor(() => expect(screen.getByTestId('detail-play-btn')).toHaveTextContent('Resume 0:45'));
    fireEvent.click(screen.getByTestId('detail-play-btn'));
    await waitFor(() => expect(screen.getByTestId('pc-video-player')).toBeInTheDocument());
    expect(screen.getByTestId('pc-open-external-player')).toBeInTheDocument();
  });

  it('shows card progress and loads Continue Watching by recent playback', async () => {
    const requests: string[] = [];
    const sampleVideo = {
      id: 7,
      source_id: 1,
      filename: 'Halfway.mp4',
      title: 'Halfway',
      path: 'C:\\Videos\\Halfway.mp4',
      ext: 'mp4',
      size_bytes: 1000,
      duration: 200,
      width: 1280,
      height: 720,
      video_codec: 'h264',
      audio_codec: 'aac',
      res_bucket: '720p',
      thumbnail_rel: null,
      thumbnail_locked: false,
      thumbnail_search_exhausted: false,
      playback_position_sec: 50,
      playback_updated_at: 20,
      has_still: false,
      has_sheet: false,
      watched: false,
      rating: null,
      primary_actress_id: null,
      primary_actress_name: null,
      primary_actress_locked: false,
      tags: [],
      added_at: 1,
      updated_at: 1,
    };
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      requests.push(url);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'default', epoch: 1, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [sampleVideo],
          facets: { formats: ['mp4'], keywords: [], actresses: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    render(<App />);
    const bar = await screen.findByTestId('watch-progress-7');
    expect(bar.querySelector('span')?.getAttribute('style')).toContain('25%');
    fireEvent.click(screen.getByTestId('continue-watching-toggle'));
    await waitFor(() => {
      expect(requests.some((url) => url.includes('continue_watching=true') && url.includes('sort_by=continue_watching'))).toBe(true);
    });
    expect(screen.getByTestId('active-filter-chips')).toHaveTextContent('Continue Watching');
  });

  it('falls back to local HLS for HEVC and after a direct-play error', async () => {
    const bodies: any[] = [];
    const hevc = {
      id: 9,
      source_id: 1,
      filename: 'Hevc.mp4',
      title: 'HEVC Clip',
      path: 'C:\\Videos\\Hevc.mp4',
      ext: 'mp4',
      size_bytes: 1000,
      duration: 180,
      width: 1920,
      height: 1080,
      video_codec: 'hevc',
      audio_codec: 'aac',
      res_bucket: '1080p',
      thumbnail_rel: null,
      thumbnail_locked: false,
      thumbnail_search_exhausted: false,
      playback_position_sec: 0,
      has_still: false,
      has_sheet: false,
      watched: false,
      rating: null,
      primary_actress_id: null,
      primary_actress_name: null,
      primary_actress_locked: false,
      tags: [],
      added_at: 1,
      updated_at: 1,
    };
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/stream-url')) {
        const body = JSON.parse(String(init?.body || '{}'));
        bodies.push(body);
        return jsonResp({
          stream_token: body.force_hls ? 'hls-tok' : 'direct-tok',
          direct_play_url: body.force_hls ? null : 'http://127.0.0.1:18421/api/stream/direct-tok/direct',
          share_original_url: 'http://127.0.0.1:18421/api/stream/direct-tok/original',
          master_m3u8_url: 'http://127.0.0.1:18421/api/stream/hls-tok/master.m3u8',
          codec: body.force_hls ? 'h264' : 'hevc',
          force_hls: Boolean(body.force_hls),
        });
      }
      if (url.includes('/api/videos/9')) return jsonResp({ video: hevc });
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'default', epoch: 1, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [hevc],
          facets: { formats: ['mp4'], keywords: [], actresses: [], pending_tag_count: 0 },
        });
      }
      if (url.includes('/revoke')) return jsonResp({ revoked: true });
      return jsonResp({});
    });

    render(<App />);
    fireEvent.click(await screen.findByTitle('Play video'));
    await waitFor(() => expect(screen.getByTestId('pc-hls-note')).toBeInTheDocument());
    expect(bodies[0]).toMatchObject({ force_hls: true, codec: 'h264', supported_codecs: ['h264'] });
    expect(screen.getByTestId('pc-video-player')).toHaveAttribute('data-playback-mode', 'hls');
    expect(screen.getByTestId('pc-open-external-player')).toBeInTheDocument();
    fireEvent.error(screen.getByTestId('pc-video-player-video'));
    await waitFor(() => expect(screen.getByTestId('pc-video-player')).toHaveAttribute('data-playback-mode', 'failed'));
    expect(screen.getByTestId('pc-video-player-error')).toHaveTextContent('Open it in the PC media player');
  });

  it('asks the backend to refresh thumbnails for one folder', async () => {
    const posts: Array<{ url: string; body: any }> = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) {
        return jsonResp({
          sources: [{ id: 3, path: 'D:\\Library', name: 'Library', status: 'online', video_count: 2, unreadable_count: 0 }],
        });
      }
      if (url.includes('/api/videos/unreadable')) return jsonResp({ items: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/thumbnails/refresh') && init?.method === 'POST') {
        posts.push({ url, body: JSON.parse(String(init.body)) });
        return jsonResp({ job: { id: 'job_thumbs', job_type: 'thumbnail_refresh', status: 'running', summary: {} } });
      }
      if (url.includes('/api/videos')) {
        return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], actresses: [], pending_tag_count: 0 } });
      }
      return jsonResp({});
    });

    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: /Folders/ }));
    fireEvent.click(await screen.findByTestId('refresh-folder-thumbnails-3'));
    await waitFor(() => expect(posts).toHaveLength(1));
    expect(posts[0].body).toEqual({ source_id: 3, blocking: false });
    expect(await screen.findByText(/Locked thumbnails stay in place/)).toBeInTheDocument();
  });

  it('switches Actresses view between Small, Medium, Large, and List and runs AI auto/manual model update checks', async () => {
    localStorage.clear();
    let checkCalls = 0;
    let applyCalls = 0;
    const basePack = {
      id: 'clip-vit-b32',
      name: 'CLIP ViT-B/32',
      version: '1.0',
      installed_version: '1.0',
      family: 'tagger',
      tasks: ['visual_tagging'],
      purpose: 'Visual tagging',
      best_use_case: 'General',
      license_name: 'MIT',
      bundled_eligible: true,
      approx_disk_mb: 340,
      approx_vram_mb: 500,
      approx_ram_mb: 800,
      component_models: [],
      ready: true,
      state: 'Ready',
      source_location: 'bundled',
      update_available: false,
      update_reason: null,
      missing_files: [],
      corrupt_files: [],
      total_download_bytes: 340000000,
    };

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ version: '0.26.0', pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/actresses/online-lookup/status')) {
        return jsonResp({ enabled: false, has_api_key: false });
      }
      if (url.includes('/api/actresses')) {
        return jsonResp({
          profile: 'default', epoch: 1,
          total: 1,
          total_pages: 1,
          items: [
            { id: 10, name: 'Jane Doe', display_name: 'Jane Doe', is_named: true, aliases: [], is_favorite: false, video_count: 3, cover_asset_rel: null, cover_locked: false },
          ],
        });
      }
      if (url.includes('/api/ai/models/check-updates')) {
        checkCalls += 1;
        return jsonResp({
          checked_at: 1700000000,
          checked_count: 1,
          updates_available_count: 1,
          updated_pack_ids: ['clip-vit-b32'],
          errors: {},
          packs: [{ ...basePack, update_available: true, update_reason: 'Updated upstream weights detected' }],
        });
      }
      if (url.includes('/api/ai/models/apply-updates')) {
        applyCalls += 1;
        return jsonResp({ started: ['clip-vit-b32'], skipped: [], count: 1 });
      }
      if (url.includes('/api/ai/settings')) {
        return jsonResp({
          profile: 'default',
          settings: {
            model_folder: 'D:\\Models',
            selected_tagger: 'clip-vit-b32',
            review_mode: 'selective',
            use_vision_for_faces: true,
            prefer_gpu: true,
            auto_check_model_updates: true,
            last_model_update_check_at: null,
          },
          hardware: { gpus: [], system_ram_total_mb: 32768, model_disk_free_mb: 100000, recommendation_note: 'CPU ok', setup_profiles: [] },
          packs: [basePack],
          downloads: {},
          updates_available_count: 0,
          auto_check_due: true,
          active_readiness: { model_id: 'clip-vit-b32', model_name: 'CLIP ViT-B/32', review_mode: 'single', ready: true, state: 'Ready', reasons: [] },
        });
      }
      return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], actresses: [], pending_tag_count: 0 } });
    });

    const { container } = render(<App />);
    fireEvent.click(await screen.findByText('Actresses'));
    await screen.findByText('Jane Doe');

    expect(container.querySelector('.actress-grid.grid-medium')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Small' }));
    expect(container.querySelector('.actress-grid.grid-small')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Large' }));
    expect(container.querySelector('.actress-grid.grid-large')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'List' }));
    expect(container.querySelector('.actress-list-view')).toBeTruthy();

    fireEvent.click(screen.getByText('AI Settings'));
    await waitFor(() => expect(checkCalls).toBe(1));
    await waitFor(() => expect(screen.getByTestId('ai-updates-available-pill')).toBeInTheDocument());
    fireEvent.click(screen.getByTestId('ai-updates-available-pill'));
    await waitFor(() => expect(screen.getByTestId('ai-apply-all-updates-btn')).toBeInTheDocument());

    fireEvent.click(screen.getByTestId('ai-check-updates-btn'));
    await waitFor(() => expect(checkCalls).toBe(2));

    fireEvent.click(screen.getByTestId('ai-apply-all-updates-btn'));
    await waitFor(() => expect(applyCalls).toBe(1));
  });

  it('0.27.0: clears finished activity history, toggles minimize-to-tray, and renders Folder Sheet without a Cover slot', async () => {
    let clearCalled = 0;
    let trayPatchValue: boolean | null = null;

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ version: '0.27.0', pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/jobs/clear') && init?.method === 'POST') {
        clearCalled += 1;
        return jsonResp({ cleared: 1, remaining_active: 1 });
      }
      if (url.includes('/api/jobs')) {
        return jsonResp({
          jobs: [
            { id: 'act1', profile: 'default', job_type: 'auto_group_faces', status: 'running', stage: 'Grouping', progress: 0.4, summary: {}, started_at: Date.now() / 1000 - 12 },
            { id: 'done1', profile: 'default', job_type: 'scan_incremental', status: 'completed', stage: 'Done', progress: 1, summary: { added: 3 }, started_at: Date.now() / 1000 - 60, finished_at: Date.now() / 1000 - 50 },
          ],
        });
      }
      if (url.includes('/api/companion/settings') && init?.method === 'PUT') {
        const parsed = JSON.parse(String(init.body));
        if (typeof parsed.minimize_to_tray === 'boolean') trayPatchValue = parsed.minimize_to_tray;
        return jsonResp({
          remote: {
            enabled_pref: false, running: false, bind_host: '0.0.0.0', port: 8443,
            allow_insecure_http_stream: false, minimize_to_tray: Boolean(parsed.minimize_to_tray),
            bonjour_name: 'vHotpot PC', username: '', credentials_configured: false,
            cert_sha256: 'abc', adapters: [{ name: 'all', ip: '0.0.0.0', label: 'All' }],
          },
          devices: [],
        });
      }
      if (url.includes('/api/companion/settings')) {
        return jsonResp({
          remote: {
            enabled_pref: false, running: false, bind_host: '0.0.0.0', port: 8443,
            allow_insecure_http_stream: false, minimize_to_tray: false,
            bonjour_name: 'vHotpot PC', username: '', credentials_configured: false,
            cert_sha256: 'abc', adapters: [{ name: 'all', ip: '0.0.0.0', label: 'All' }],
          },
          devices: [],
        });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/actresses')) return jsonResp({ items: [], total: 0, total_pages: 1 });
      if (url.includes('/api/videos/99')) {
        return jsonResp({
          video: {
            id: 99, source_id: 1, path: 'C:\\Lib\\Scene.mp4', filename: 'Scene.mp4', title: 'Scene 99',
            ext: 'mp4', size_bytes: 5000, duration: 200, width: 1920, height: 1080, fps: 30, bitrate: 3000000,
            video_codec: 'h264', audio_codec: 'aac', res_bucket: '1080p', watched: false, rating: null,
            primary_actress_id: null, primary_actress_name: null, primary_actress_locked: false,
            thumbnail_rel: null, thumbnail_locked: false, thumbnail_search_exhausted: false,
            has_still: true, still_kind: 'cover', still_path: 'C:\\Lib\\Scene-cover.jpg',
            has_sheet: true, sheet_path: 'C:\\Lib\\Scene-sheet.jpg', sheet_preview_rel: null, sheet_meta: null,
            analyzed_model_id: null, analyzed_models_used: [], tags: [], thumbnail_candidates: [],
            sidecars: [], cast_matches: [], rejected_tags: [], added_at: 1, updated_at: 1,
          },
        });
      }
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'default', epoch: 1, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [{
            id: 99, source_id: 1, path: 'C:\\Lib\\Scene.mp4', filename: 'Scene.mp4', title: 'Scene 99',
            ext: 'mp4', size_bytes: 5000, duration: 200, width: 1920, height: 1080, res_bucket: '1080p',
            watched: false, rating: null, primary_actress_id: null, primary_actress_name: null,
            primary_actress_locked: false, thumbnail_rel: null, thumbnail_locked: false,
            thumbnail_search_exhausted: false, has_still: true, still_kind: 'cover', still_path: 'C:\\Lib\\Scene-cover.jpg',
            has_sheet: true, sheet_path: 'C:\\Lib\\Scene-sheet.jpg', sheet_preview_rel: null, sheet_meta: null,
            analyzed_model_id: null, analyzed_models_used: [], tags: [], added_at: 1, updated_at: 1,
          }],
          facets: { formats: ['mp4'], keywords: [], actresses: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    render(<App />);

    // 1. Video Details shows the Screenshot Sheet and omits the Cover slot
    fireEvent.click(await screen.findByText('Scene 99'));
    await waitFor(() => expect(screen.getByTestId('detail-sheet-card')).toBeInTheDocument());
    expect(screen.getByText('Folder Sheet')).toBeInTheDocument();
    expect(screen.queryByTestId('detail-ai-cover-btn')).not.toBeInTheDocument();
    expect(screen.queryByText('Folder Cover')).not.toBeInTheDocument();
    expect(screen.queryByText('Generate AI Cover')).not.toBeInTheDocument();

    // 2. Companion Devices renders & persists Minimize to System Tray toggle
    fireEvent.click(screen.getByText('Companion Devices'));
    const trayBox = await screen.findByTestId('minimize-to-tray-toggle');
    fireEvent.click(trayBox);
    await waitFor(() => expect(trayPatchValue).toBe(true));

    // 3. Job Status shows Active & Recent sections and clears finished jobs
    fireEvent.click(screen.getByText('Job Status'));
    await waitFor(() => expect(screen.getByText('Active Tasks (1)')).toBeInTheDocument());
    expect(screen.getByText('Recent Activity (1)')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('jobs-clear-btn'));
    await waitFor(() => expect(clearCalled).toBe(1));
  });

  it('0.28.0: uses ETag / If-None-Match 304 caching across tab switches without dropping state', async () => {
    let videoCalls = 0;
    let sawIfNoneMatch = false;

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      const reqHeaders = (init?.headers || {}) as Record<string, string>;
      if (url.includes('/api/health')) {
        return jsonResp({ version: '0.28.0', pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/actresses')) {
        return new Response(JSON.stringify({
          profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [],
        }), { status: 200, headers: { 'Content-Type': 'application/json', ETag: 'W/"act-v1"' } });
      }
      if (url.includes('/api/videos')) {
        videoCalls += 1;
        if (reqHeaders['If-None-Match'] === 'W/"vid-v1"') {
          sawIfNoneMatch = true;
          return new Response(null, { status: 304, headers: { ETag: 'W/"vid-v1"' } });
        }
        return new Response(JSON.stringify({
          profile: 'default', epoch: 1, catalogue_rev: 1, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [{
            id: 77, source_id: 1, path: 'C:\\Cached.mp4', filename: 'Cached.mp4', title: 'Cached Video 77',
            ext: 'mp4', size_bytes: 1000, duration: 200, width: 1920, height: 1080, res_bucket: '1080p',
            watched: false, rating: null, primary_actress_id: null, primary_actress_name: null,
            primary_actress_locked: false, thumbnail_rel: null, thumbnail_locked: false,
            thumbnail_search_exhausted: false, has_still: false, still_kind: null, still_path: null,
            has_sheet: false, sheet_path: null, sheet_preview_rel: null, sheet_meta: null,
            analyzed_model_id: null, analyzed_models_used: [], tags: [], added_at: 1, updated_at: 1,
          }],
          facets: { formats: ['mp4'], keywords: [], actresses: [], pending_tag_count: 0 },
        }), { status: 200, headers: { 'Content-Type': 'application/json', ETag: 'W/"vid-v1"' } });
      }
      return jsonResp({});
    });

    render(<App />);
    await waitFor(() => expect(screen.getByText('Cached Video 77')).toBeInTheDocument());
    expect(videoCalls).toBeGreaterThanOrEqual(1);

    // Switch to Actresses and back to Videos -> MUST send If-None-Match and keep 'Cached Video 77' on 304!
    fireEvent.click(screen.getByText('Actresses'));
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Actresses' })).toBeInTheDocument());
    fireEvent.click(screen.getByText('Videos'));
    await waitFor(() => expect(screen.getByText('Cached Video 77')).toBeInTheDocument());
    await waitFor(() => expect(sawIfNoneMatch).toBe(true));
  });

  it('0.29.3: switches between Standard CLIP and Adult-Movie Auto-Tagging and displays friendly job titles', async () => {
    const putBodies: any[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/ai/settings') && init?.method === 'PUT') {
        const body = JSON.parse(String(init.body));
        putBodies.push(body);
        return jsonResp({
          profile: 'default',
          settings: {
            model_folder: 'D:\\Models',
            selected_tagger: body.selected_tagger ?? 'stashtag-adult-onnx',
            combine_adult_with_clip: body.combine_adult_with_clip ?? true,
            review_mode: 'selective',
            use_vision_for_faces: true,
            prefer_gpu: true,
          },
          hardware: { gpus: [], system_ram_total_mb: 16384, model_disk_free_mb: 50000, recommendation_note: 'ok', setup_profiles: [] },
          packs: [
            { id: 'clip-vit-b32', name: 'CLIP ViT-B/32', version: 'v1', installed_version: 'v1', family: 'tagger', tagger_category: 'general', tasks: ['visual_tagging'], purpose: 'Standard', best_use_case: 'General', license_name: 'MIT', bundled_eligible: true, approx_disk_mb: 89, approx_vram_mb: 550, approx_ram_mb: 900, component_models: [], ready: true, state: 'Ready', source_location: 'bundled', update_available: false, missing_files: [], corrupt_files: [], total_download_bytes: 89000000 },
            { id: 'stashtag-adult-onnx', name: 'StashTag Adult Video Tagger (ONNX)', version: 'v1', installed_version: null, family: 'tagger', tagger_category: 'adult', tasks: ['adult_video_tagging'], purpose: 'Adult', best_use_case: 'Adult movies', license_name: 'Community', bundled_eligible: false, approx_disk_mb: 336, approx_vram_mb: 900, approx_ram_mb: 1200, component_models: [], ready: false, state: 'Not Installed', source_location: null, update_available: false, missing_files: ['stashtag_model.onnx'], corrupt_files: [], total_download_bytes: 351548665 },
          ],
          downloads: {},
          active_readiness: { model_id: body.selected_tagger ?? 'stashtag-adult-onnx', model_name: 'StashTag Adult Video Tagger (ONNX)', review_mode: 'single', ready: false, state: 'Not Installed', reasons: ['Missing required files: stashtag_model.onnx'] },
        });
      }
      if (url.includes('/api/health')) {
        return jsonResp({ version: '0.29.3', pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) {
        return jsonResp({
          jobs: [
            { id: 'j1', profile: 'default', job_type: 'face_auto_group', status: 'completed', stage: 'Done', progress: 1, summary: {}, started_at: 100, finished_at: 110 },
            { id: 'j2', profile: 'default', job_type: 'face_scan_folder', status: 'completed', stage: 'Done', progress: 1, summary: {}, started_at: 100, finished_at: 115 },
            { id: 'j3', profile: 'default', job_type: 'catalogue_analysis', status: 'completed', stage: 'Done', progress: 1, summary: {}, started_at: 100, finished_at: 120 },
          ],
        });
      }
      if (url.includes('/api/ai/settings')) {
        return jsonResp({
          profile: 'default',
          settings: {
            model_folder: 'D:\\Models',
            selected_tagger: 'clip-vit-b32',
            combine_adult_with_clip: true,
            review_mode: 'selective',
            use_vision_for_faces: true,
            prefer_gpu: true,
          },
          hardware: { gpus: [], system_ram_total_mb: 16384, model_disk_free_mb: 50000, recommendation_note: 'ok', setup_profiles: [] },
          packs: [
            { id: 'clip-vit-b32', name: 'CLIP ViT-B/32', version: 'v1', installed_version: 'v1', family: 'tagger', tagger_category: 'general', tasks: ['visual_tagging'], purpose: 'Standard', best_use_case: 'General', license_name: 'MIT', bundled_eligible: true, approx_disk_mb: 89, approx_vram_mb: 550, approx_ram_mb: 900, component_models: [], ready: true, state: 'Ready', source_location: 'bundled', update_available: false, missing_files: [], corrupt_files: [], total_download_bytes: 89000000 },
            { id: 'stashtag-adult-onnx', name: 'StashTag Adult Video Tagger (ONNX)', version: 'v1', installed_version: null, family: 'tagger', tagger_category: 'adult', tasks: ['adult_video_tagging'], purpose: 'Adult', best_use_case: 'Adult movies', license_name: 'Community', bundled_eligible: false, approx_disk_mb: 336, approx_vram_mb: 900, approx_ram_mb: 1200, component_models: [], ready: false, state: 'Not Installed', source_location: null, update_available: false, missing_files: ['stashtag_model.onnx'], corrupt_files: [], total_download_bytes: 351548665 },
          ],
          downloads: {},
          active_readiness: { model_id: 'clip-vit-b32', model_name: 'CLIP ViT-B/32', review_mode: 'single', ready: true, state: 'Ready', reasons: [] },
        });
      }
      return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], actresses: [], pending_tag_count: 0 } });
    });

    render(<App />);
    fireEvent.click(await screen.findByText('AI Settings'));
    await waitFor(() => expect(screen.getByTestId('tagging-mode-adult-btn')).toBeInTheDocument());
    fireEvent.click(screen.getByTestId('tagging-mode-adult-btn'));
    await waitFor(() => expect(putBodies.some((b) => b.selected_tagger === 'stashtag-adult-onnx')).toBe(true));
    await waitFor(() => expect(screen.getByTestId('ai-download-active-btn')).toBeInTheDocument());
    expect(screen.getByTestId('combine-adult-clip-row')).toBeInTheDocument();

    fireEvent.click(screen.getByText('Job Status'));
    await waitFor(() => expect(screen.getByText('Auto-Group Saved Faces')).toBeInTheDocument());
    expect(screen.getByText('Face Scan (Folder)')).toBeInTheDocument();
    expect(screen.getByText('AI Catalogue Analysis')).toBeInTheDocument();
  });

  it('0.30.0: renders iOS 27 Liquid Glass design elements and switches between Light and Dark glass modes', async () => {
    localStorage.clear();
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ version: '0.30.0', pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'default',
          epoch: 1,
          page: 1,
          page_size: 48,
          total: 0,
          total_pages: 1,
          items: [],
          facets: { formats: [], keywords: [], actresses: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    const { container } = render(<App />);
    await waitFor(() => expect(screen.getByTestId('theme-mode-switch')).toBeInTheDocument());
    expect(container.querySelector('.brand-mark')).toBeTruthy();
    expect(container.querySelector('.segmented-glass')).toBeTruthy();

    fireEvent.click(screen.getByTestId('theme-dark-btn'));
    await waitFor(() => expect(document.documentElement.dataset.theme).toBe('dark'));
    expect(localStorage.getItem('vh_theme_mode')).toBe('dark');

    fireEvent.click(screen.getByTestId('theme-light-btn'));
    await waitFor(() => expect(document.documentElement.dataset.theme).toBe('light'));
    expect(localStorage.getItem('vh_theme_mode')).toBe('light');
  });

  it('1.0.1: ProfileSwitchModal supports password toggle, mismatch check, backdrop/Esc close, and clears facets on lock', async () => {
    let activeProfile: 'default' | 'superuser' = 'default';
    let epoch = 1;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ version: '1.0.1', pc_session: { profile: activeProfile, epoch, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/profiles/superuser/setup') && init?.method === 'POST') {
        activeProfile = 'superuser';
        epoch = 2;
        return jsonResp({ profile: 'superuser', epoch: 2, superuser_initialized: true, superuser_unlocked: true });
      }
      if (url.includes('/api/profiles/superuser/lock') && init?.method === 'POST') {
        activeProfile = 'default';
        epoch = 3;
        return jsonResp({ profile: 'default', epoch: 3, superuser_initialized: true, superuser_unlocked: false, cancelled_jobs: 0 });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: activeProfile,
          epoch,
          page: 1,
          page_size: 48,
          total: activeProfile === 'superuser' ? 1 : 0,
          total_pages: 1,
          items: activeProfile === 'superuser'
            ? [{
              id: 501, source_id: 1, path: 'C:\\su.mp4', filename: 'su.mp4', title: 'Secret Vault Clip',
              ext: 'mp4', size_bytes: 1000, duration: 200, width: 1920, height: 1080, res_bucket: '1080p',
              watched: false, rating: null, primary_actress_id: null, primary_actress_name: null,
              primary_actress_locked: false, thumbnail_rel: null, thumbnail_locked: false,
              thumbnail_search_exhausted: false, has_still: false, still_kind: null, still_path: null,
              has_sheet: false, sheet_path: null, sheet_preview_rel: null, sheet_meta: null,
              analyzed_model_id: null, analyzed_models_used: [], tags: [], added_at: 1, updated_at: 1,
            }]
            : [],
          facets: activeProfile === 'superuser'
            ? { formats: ['mp4'], keywords: [{ tag: 'secret-tag', count: 1 }], actresses: [], pending_tag_count: 1 }
            : { formats: [], keywords: [], actresses: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    render(<App />);
    const openBtn = await screen.findByTestId('open-superuser-btn');
    fireEvent.click(openBtn);
    await waitFor(() => expect(screen.getByTestId('profile-switch-modal')).toBeInTheDocument());

    // Backdrop click closes modal
    fireEvent.click(screen.getByTestId('profile-switch-backdrop'));
    await waitFor(() => expect(screen.queryByTestId('profile-switch-modal')).not.toBeInTheDocument());

    // Reopen and verify Escape closes modal
    fireEvent.click(screen.getByTestId('open-superuser-btn'));
    await waitFor(() => expect(screen.getByTestId('profile-switch-modal')).toBeInTheDocument());
    fireEvent.keyDown(window, { key: 'Escape' });
    await waitFor(() => expect(screen.queryByTestId('profile-switch-modal')).not.toBeInTheDocument());

    // Reopen, toggle password visibility, check mismatch validation, then create Super User
    fireEvent.click(screen.getByTestId('open-superuser-btn'));
    const pwInput = await screen.findByTestId('superuser-password-input');
    const confirmInput = screen.getByTestId('superuser-confirm-input');
    expect(pwInput).toHaveAttribute('type', 'password');
    fireEvent.click(screen.getByTestId('superuser-password-toggle'));
    expect(pwInput).toHaveAttribute('type', 'text');

    fireEvent.change(pwInput, { target: { value: 'StrongPass123!' } });
    fireEvent.change(confirmInput, { target: { value: 'Mismatch123!' } });
    expect(screen.getByTestId('password-mismatch-warning')).toBeInTheDocument();
    expect(screen.getByTestId('superuser-submit-btn')).toBeDisabled();

    fireEvent.change(confirmInput, { target: { value: 'StrongPass123!' } });
    expect(screen.queryByTestId('password-mismatch-warning')).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId('superuser-submit-btn'));

    await waitFor(() => expect(screen.getByText('Secret Vault Clip')).toBeInTheDocument());

    // Lock Super User -> clears vault items & returns cleanly to Default
    fireEvent.click(screen.getByTestId('lock-superuser-btn'));
    await waitFor(() => expect(screen.queryByText('Secret Vault Clip')).not.toBeInTheDocument());
    expect(screen.getByTestId('open-superuser-btn')).toBeInTheDocument();
  });

  it('forwards window.__VHOTPOT_IPC_TOKEN__ on apiRequest and asset URL helpers', async () => {
    const clientMod = await import('../api/client');
    (window as any).__VHOTPOT_IPC_TOKEN__ = 'deadbeef1234';
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResp({ ok: true }));
    try {
      await clientMod.apiRequest('/api/health', { skipEpochHeaders: true });
      const callOpts = fetchSpy.mock.calls[0]?.[1] as RequestInit | undefined;
      const hdrs = new Headers(callOpts?.headers);
      expect(hdrs.get('X-VHotpot-IPC-Token')).toBe('deadbeef1234');
      expect(clientMod.assetUrl('default', 'thumbs/a.jpg')).toContain('ipc_token=deadbeef1234');
      expect(clientMod.stillImageUrl(7)).toContain('ipc_token=deadbeef1234');
      expect(clientMod.sheetImageUrl(7, true)).toContain('ipc_token=deadbeef1234');
    } finally {
      delete (window as any).__VHOTPOT_IPC_TOKEN__;
    }
  });

  it('restores VideoDetailView on Back from Video -> Actress drill-down round-trip', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ version: '1.0.9', pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/actresses/online-lookup/status')) return jsonResp({ enabled: false, has_api_key: false });
      if (url.includes('/api/actresses/11')) {
        return jsonResp({
          actress: { id: 11, name: 'Elena Vance', display_name: 'Elena Vance', is_named: true, is_favorite: false, cover_asset_rel: null, cover_locked: false, video_count: 1, aliases: [] },
          videos: [],
          portrait_candidates: [],
        });
      }
      if (url.includes('/api/actresses')) {
        return jsonResp({ items: [{ id: 11, name: 'Elena Vance', display_name: 'Elena Vance', is_named: true, is_favorite: false, cover_asset_rel: null, cover_locked: false, video_count: 1, aliases: [] }], total: 1, total_pages: 1 });
      }
      if (url.includes('/api/videos/42')) {
        return jsonResp({
          video: {
            id: 42, source_id: 1, path: 'C:\\clip42.mp4', filename: 'clip42.mp4', title: 'Round Trip Clip',
            ext: 'mp4', size_bytes: 5000, duration: 200, width: 1920, height: 1080, fps: 30, bitrate: 3000000,
            video_codec: 'h264', audio_codec: 'aac', res_bucket: '1080p', watched: false, rating: null,
            primary_actress_id: 11, primary_actress_name: 'Elena Vance', primary_actress_locked: false,
            thumbnail_rel: null, thumbnail_locked: false, thumbnail_search_exhausted: false,
            has_still: false, still_kind: null, still_path: null, has_sheet: false, sheet_path: null,
            sheet_preview_rel: null, sheet_meta: null, analyzed_model_id: null, analyzed_models_used: [],
            tags: [], rejected_tags: [], thumbnail_candidates: [],
            cast_matches: [{ actress_id: 11, name: 'Elena Vance', is_named: true, is_primary: true, observation_count: 4 }],
            added_at: 1, updated_at: 1,
          },
        });
      }
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'default', epoch: 1, page: 1, page_size: 48, total: 1, total_pages: 1,
          items: [{
            id: 42, source_id: 1, path: 'C:\\clip42.mp4', filename: 'clip42.mp4', title: 'Round Trip Clip',
            ext: 'mp4', size_bytes: 5000, duration: 200, width: 1920, height: 1080, res_bucket: '1080p',
            watched: false, rating: null, primary_actress_id: 11, primary_actress_name: 'Elena Vance',
            primary_actress_locked: false, thumbnail_rel: null, thumbnail_locked: false,
            thumbnail_search_exhausted: false, has_still: false, still_kind: null, still_path: null,
            has_sheet: false, sheet_path: null, sheet_preview_rel: null, sheet_meta: null,
            analyzed_model_id: null, analyzed_models_used: [], tags: [], added_at: 1, updated_at: 1,
          }],
          facets: { formats: ['mp4'], keywords: [], actresses: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });

    render(<App />);
    const cardTitle = await screen.findByText('Round Trip Clip');
    fireEvent.click(cardTitle);
    await waitFor(() => expect(screen.getByTestId('detail-hero-stage')).toBeInTheDocument());

    // Open Actress drill-down from inside Video Details
    fireEvent.click(screen.getByRole('button', { name: /Elena Vance/i }));
    await waitFor(() => expect(screen.getByTestId('actress-back-btn')).toBeInTheDocument());

    // Back from Actress MUST return to Video Details (NOT catalogue root)
    fireEvent.click(screen.getByTestId('actress-back-btn'));
    await waitFor(() => expect(screen.getByTestId('detail-hero-stage')).toBeInTheDocument());
    expect(screen.getByText('Round Trip Clip')).toBeInTheDocument();
  });

  it('renders online performer lookup modal while inside Actress Details drill-down', async () => {
    const { ActressesView } = await import('../components/ActressesView');
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/actresses/online-lookup/status')) {
        return jsonResp({ enabled: true, has_api_key: true });
      }
      if (url.includes('/api/actresses/online-lookup/confirm')) {
        return jsonResp({
          destination: 'Google Cloud Vision + Wikidata',
          data_sent: 'One representative portrait crop leaves this PC.',
          scope: 'single actress',
          count: 1,
          crops: [{ actress_id: 7, current_name: 'Unidentified #7', crop_asset_rel: null }],
        });
      }
      if (url.includes('/api/actresses/7')) {
        return jsonResp({
          actress: { id: 7, name: null, display_name: 'Unidentified #7', is_named: false, is_favorite: false, cover_asset_rel: null, cover_locked: false, video_count: 2, aliases: [] },
          videos: [],
          portrait_candidates: [],
        });
      }
      return jsonResp({ items: [], total: 0, total_pages: 1 });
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
        selectedActressId={7}
        onSelectActress={() => {}}
        onOpenVideo={() => {}}
      />,
    );

    const lookupBtn = await screen.findByRole('button', { name: /Online performer search/i });
    fireEvent.click(lookupBtn);
    await waitFor(() => expect(screen.getByText('Confirm online performer lookup')).toBeInTheDocument());
    expect(screen.getByText(/Google Cloud Vision \+ Wikidata/i)).toBeInTheDocument();
  });

  it('1.0.3: AISettingsView shows Download button when stale dl.state is Ready but pack.ready is false', async () => {
    const { AISettingsView } = await import('../components/AISettingsView');
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/ai/settings')) {
        return jsonResp({
          profile: 'default',
          settings: {
            model_folder: 'D:\\Models',
            selected_tagger: 'clip-vit-b32',
            combine_adult_with_clip: true,
            review_mode: 'selective',
            use_vision_for_faces: false,
            prefer_gpu: true,
          },
          hardware: { gpus: [], system_ram_total_mb: 16384, model_disk_free_mb: 50000, recommendation_note: 'ok', setup_profiles: [] },
          packs: [
            {
              id: 'adaface-ir101',
              name: 'AdaFace IR-101',
              version: 'v1',
              installed_version: null,
              family: 'face',
              tasks: ['face_embedding'],
              purpose: 'Extra face backbone',
              best_use_case: 'Hard lighting',
              license_name: 'MIT',
              bundled_eligible: false,
              approx_disk_mb: 250,
              approx_vram_mb: 800,
              approx_ram_mb: 1200,
              component_models: [],
              ready: false,
              state: 'Not Installed',
              source_location: null,
              update_available: false,
              missing_files: ['adaface.onnx'],
              corrupt_files: [],
              total_download_bytes: 250000000,
            },
          ],
          downloads: {
            'adaface-ir101': {
              pack_id: 'adaface-ir101',
              state: 'Ready',
              current_file: '',
              bytes_received: 250000000,
              bytes_total: 250000000,
              percent: 100,
              speed_bps: 0,
              retries: 0,
              error: null,
            },
          },
          active_readiness: { model_id: 'clip-vit-b32', model_name: 'CLIP', review_mode: 'single', ready: true, state: 'Ready', reasons: [] },
        });
      }
      return jsonResp({});
    });

    render(<AISettingsView profile="default" epoch={1} sources={[]} downloadUpdates={{}} />);
    await waitFor(() => expect(screen.getByTestId('ai-settings-tab-models')).toBeInTheDocument());
    fireEvent.click(screen.getByTestId('ai-settings-tab-models'));
    await waitFor(() => expect(screen.getByText('AdaFace IR-101')).toBeInTheDocument());
    expect(screen.getByRole('button', { name: /^Download$/i })).toBeInTheDocument();
  });

  it('1.0.3: ActressesView shows error state and Retry button when detail load fails', async () => {
    const { ActressesView } = await import('../components/ActressesView');
    let failOnce = true;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/actresses/online-lookup/status')) {
        return jsonResp({ enabled: false, has_api_key: false });
      }
      if (url.includes('/api/actresses/99')) {
        if (failOnce) {
          failOnce = false;
          return new Response(JSON.stringify({ detail: 'Temporary actress lookup failure' }), {
            status: 500,
            headers: { 'Content-Type': 'application/json' },
          });
        }
        return jsonResp({
          actress: { id: 99, name: 'Retry Star', display_name: 'Retry Star', is_named: true, is_favorite: false, cover_asset_rel: null, cover_locked: false, video_count: 1, aliases: [] },
          videos: [],
          portrait_candidates: [],
        });
      }
      return jsonResp({ items: [], total: 0, total_pages: 1 });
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
        selectedActressId={99}
        onSelectActress={() => {}}
        onOpenVideo={() => {}}
      />,
    );

    await waitFor(() => expect(screen.getByText(/Temporary actress lookup failure/i)).toBeInTheDocument());
    const retryBtn = screen.getByRole('button', { name: /Retry/i });
    fireEvent.click(retryBtn);
    await waitFor(() => expect(screen.getByText('Retry Star')).toBeInTheDocument());
  });

  it('1.0.3: CompanionView shows Refresh status button on Windows Firewall row', async () => {
    const { CompanionView } = await import('../components/CompanionView');
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/companion/settings')) {
        return jsonResp({
          remote: {
            enabled_pref: false,
            running: false,
            bind_host: '0.0.0.0',
            port: 8443,
            active_host: '0.0.0.0',
            active_port: 8443,
            bonjour_name: 'vHotpot PC',
            allow_insecure_http_stream: false,
            minimize_to_tray: false,
            credentials_configured: true,
            username: 'alice',
            cert_sha256: 'abc123',
            adapters: [{ name: 'All', ip: '0.0.0.0', label: 'All adapters' }],
            reachable_ips: [],
          },
          devices: [],
        });
      }
      if (url.includes('/api/companion/firewall')) {
        return jsonResp({ supported: true, configured: false, ports: [8443] });
      }
      return jsonResp({});
    });

    render(<CompanionView />);
    await waitFor(() => expect(screen.getByRole('button', { name: /Refresh status/i })).toBeInTheDocument());
    expect(screen.getByRole('button', { name: /Allow Port/i })).toBeInTheDocument();
  });

  it('lets the PC remove a revoked companion device from the paired list', async () => {
    const { CompanionView } = await import('../components/CompanionView');
    let devices = [
      {
        device_id: 'dev_old',
        name: 'Old iPhone',
        model: 'iPhone',
        platform: 'iOS',
        revoked: true,
        connected: false,
      },
    ];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/companion/settings')) {
        return jsonResp({
          remote: {
            enabled_pref: false,
            running: false,
            bind_host: '0.0.0.0',
            port: 8443,
            active_host: '0.0.0.0',
            active_port: 8443,
            bonjour_name: 'vHotpot PC',
            allow_insecure_http_stream: false,
            minimize_to_tray: false,
            credentials_configured: true,
            username: 'alice',
            cert_sha256: 'abc123',
            adapters: [{ name: 'All', ip: '0.0.0.0', label: 'All adapters' }],
            reachable_ips: [],
          },
          devices,
        });
      }
      if (url.includes('/api/companion/firewall')) {
        return jsonResp({ supported: true, configured: false, ports: [8443] });
      }
      if (url.includes('/api/companion/devices/dev_old/forget') && init?.method === 'POST') {
        devices = [];
        return jsonResp({ devices });
      }
      return jsonResp({});
    });

    render(<CompanionView />);
    expect(await screen.findByText('Old iPhone')).toBeInTheDocument();
    expect(screen.getByText('Revoked')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Remove from list/i }));
    await waitFor(() => expect(screen.queryByText('Old iPhone')).not.toBeInTheDocument());
    expect(screen.getByText('No companion devices paired yet.')).toBeInTheDocument();
  });

  it('1.0.5: Apply recommended setup writes CLIP tagging and keeps grouping vision review', async () => {
    const putBodies: any[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/ai/settings') && init?.method === 'PUT') {
        const body = JSON.parse(String(init.body));
        putBodies.push(body);
        return jsonResp({
          profile: 'default',
          settings: {
            model_folder: 'D:\\Models',
            selected_tagger: body.selected_tagger ?? 'clip-vit-b32',
            review_mode: body.review_mode ?? 'selective',
            use_vision_for_faces: body.use_vision_for_faces ?? true,
            combine_adult_with_clip: body.combine_adult_with_clip ?? true,
            prefer_gpu: body.prefer_gpu ?? true,
          },
          hardware: {
            gpus: [{ name: 'NVIDIA GeForce RTX 5090', vram_total_mb: 32607, vram_free_mb: 29000 }],
            system_ram_total_mb: 65536,
            model_disk_free_mb: 500000,
            recommended_pack: 'clip-vit-b32',
            recommended_review_mode: 'selective',
            recommended_use_vision_for_faces: true,
            recommendation_note: 'Tag with CLIP ViT-B/32. Keep Multi-model Vision Review for Auto Grouping.',
            setup_profiles: [],
          },
          packs: [
            { id: 'clip-vit-b32', name: 'CLIP ViT-B/32', version: 'v1', installed_version: 'v1', family: 'tagger', tagger_category: 'general', tasks: ['visual_tagging'], purpose: 'Standard', best_use_case: 'General', license_name: 'MIT', bundled_eligible: true, approx_disk_mb: 89, approx_vram_mb: 550, approx_ram_mb: 900, component_models: [], ready: true, state: 'Ready', source_location: 'bundled', update_available: false, missing_files: [], corrupt_files: [], total_download_bytes: 89000000 },
            { id: 'multi-model-vision', name: 'Multi-model Vision Review', version: '0.15.3', installed_version: '0.15.3', family: 'vision_review', tagger_category: 'review', tasks: ['vision_review'], purpose: '3-stage VLM', best_use_case: 'Grouping review', license_name: 'Apache-2.0', bundled_eligible: false, approx_disk_mb: 17400, approx_vram_mb: 10500, approx_ram_mb: 16384, component_models: ['Qwen2.5-VL 7B', 'MiniCPM-V 4.5', 'Qwen3.5-9B'], ready: true, state: 'Ready', source_location: 'custom', update_available: false, missing_files: [], corrupt_files: [], total_download_bytes: 17000000000 },
          ],
          downloads: {},
          active_readiness: { model_id: body.selected_tagger ?? 'clip-vit-b32', model_name: 'CLIP ViT-B/32', review_mode: 'single', ready: true, state: 'Ready', reasons: [] },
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
          profile: 'default',
          settings: {
            model_folder: 'D:\\Models',
            selected_tagger: 'multi-model-vision',
            review_mode: 'selective',
            use_vision_for_faces: true,
            combine_adult_with_clip: true,
            prefer_gpu: true,
          },
          hardware: {
            gpus: [{ name: 'NVIDIA GeForce RTX 5090', vram_total_mb: 32607, vram_free_mb: 29000 }],
            system_ram_total_mb: 65536,
            model_disk_free_mb: 500000,
            recommended_pack: 'clip-vit-b32',
            recommended_review_mode: 'selective',
            recommended_use_vision_for_faces: true,
            recommendation_note: 'Tag with CLIP ViT-B/32. Keep Multi-model Vision Review for Auto Grouping.',
            setup_profiles: [],
          },
          packs: [
            { id: 'clip-vit-b32', name: 'CLIP ViT-B/32', version: 'v1', installed_version: 'v1', family: 'tagger', tagger_category: 'general', tasks: ['visual_tagging'], purpose: 'Standard', best_use_case: 'General', license_name: 'MIT', bundled_eligible: true, approx_disk_mb: 89, approx_vram_mb: 550, approx_ram_mb: 900, component_models: [], ready: true, state: 'Ready', source_location: 'bundled', update_available: false, missing_files: [], corrupt_files: [], total_download_bytes: 89000000 },
            { id: 'multi-model-vision', name: 'Multi-model Vision Review', version: '0.15.3', installed_version: '0.15.3', family: 'vision_review', tagger_category: 'review', tasks: ['vision_review'], purpose: '3-stage VLM', best_use_case: 'Grouping review', license_name: 'Apache-2.0', bundled_eligible: false, approx_disk_mb: 17400, approx_vram_mb: 10500, approx_ram_mb: 16384, component_models: ['Qwen2.5-VL 7B', 'MiniCPM-V 4.5', 'Qwen3.5-9B'], ready: true, state: 'Ready', source_location: 'custom', update_available: false, missing_files: [], corrupt_files: [], total_download_bytes: 17000000000 },
          ],
          downloads: {},
          active_readiness: { model_id: 'multi-model-vision', model_name: 'Multi-model Vision Review', review_mode: 'selective', ready: true, state: 'Ready', reasons: [] },
        });
      }
      return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], pending_tag_count: 0 } });
    });

    render(<App />);
    fireEvent.click(await screen.findByText('AI Settings'));
    await waitFor(() => expect(screen.getByRole('button', { name: /Apply recommended setup/i })).toBeInTheDocument());
    expect(screen.queryByTestId('ai-feature-pipeline-overview')).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId('ai-how-it-works-toggle'));
    expect(screen.getByTestId('ai-feature-pipeline-overview')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('ai-settings-tab-faces'));
    expect(screen.getByTestId('ai-review-mode-presets')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('ai-settings-tab-tagging'));
    expect(screen.getByTestId('tagging-mode-general-btn')).not.toHaveClass('is-selected');
    fireEvent.click(screen.getByRole('button', { name: /Apply recommended setup/i }));
    await waitFor(() => expect(putBodies.length).toBe(1));
    expect(putBodies[0]).toMatchObject({
      selected_tagger: 'clip-vit-b32',
      review_mode: 'selective',
      use_vision_for_faces: true,
      combine_adult_with_clip: true,
    });
    await waitFor(() => expect(screen.getByTestId('ai-tagger-select')).toHaveValue('clip-vit-b32'));
    expect(screen.getByTestId('tagging-mode-general-btn')).toHaveClass('is-selected');
  });

  it('redesigns AI Settings into a status strip, sub-tabs, preset cards, and inline pack downloads', async () => {
    const putBodies: any[] = [];
    const downloadCalls: string[] = [];
    const missingVisionPack = {
      id: 'multi-model-vision',
      name: 'Multi-model Vision Review',
      version: '0.15.3',
      installed_version: null,
      family: 'vision_review',
      tagger_category: 'review',
      tasks: ['vision_review'],
      purpose: '3-stage VLM',
      best_use_case: 'Grouping review',
      license_name: 'Apache-2.0',
      bundled_eligible: false,
      approx_disk_mb: 17400,
      approx_vram_mb: 10500,
      approx_ram_mb: 16384,
      component_models: ['Qwen2.5-VL 7B', 'MiniCPM-V 4.5', 'Qwen3.5-9B'],
      ready: false,
      state: 'Not Installed',
      source_location: null,
      update_available: false,
      missing_files: ['qwen.gguf'],
      corrupt_files: [],
      total_download_bytes: 17000000000,
    };
    const clipPack = {
      id: 'clip-vit-b32',
      name: 'CLIP ViT-B/32',
      version: 'v1',
      installed_version: 'v1',
      family: 'tagger',
      tagger_category: 'general',
      tasks: ['visual_tagging'],
      purpose: 'Standard',
      best_use_case: 'General',
      license_name: 'MIT',
      bundled_eligible: true,
      approx_disk_mb: 89,
      approx_vram_mb: 550,
      approx_ram_mb: 900,
      component_models: [],
      ready: true,
      state: 'Ready',
      source_location: 'bundled',
      update_available: false,
      missing_files: [],
      corrupt_files: [],
      total_download_bytes: 89000000,
    };

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/ai/settings') && init?.method === 'PUT') {
        const body = JSON.parse(String(init.body));
        putBodies.push(body);
        return jsonResp({
          profile: 'default',
          settings: {
            model_folder: 'D:\\Models',
            selected_tagger: body.selected_tagger ?? 'clip-vit-b32',
            review_mode: body.review_mode ?? 'selective',
            use_vision_for_faces: body.use_vision_for_faces ?? true,
            combine_adult_with_clip: true,
            prefer_gpu: true,
          },
          installed_models_bytes: 89000000,
          vision_runtime_available: true,
          hardware: {
            gpus: [{ name: 'NVIDIA GeForce RTX 5090', vram_total_mb: 32607, vram_free_mb: 29000 }],
            system_ram_total_mb: 65536,
            model_disk_free_mb: 500000,
            recommended_pack: 'clip-vit-b32',
            recommended_review_mode: 'selective',
            recommended_use_vision_for_faces: false,
            recommendation_note: 'CLIP tagging is recommended on this GPU.',
            setup_profiles: [],
          },
          packs: [clipPack, missingVisionPack],
          downloads: {},
          updates_available_count: 2,
          active_readiness: { model_id: 'clip-vit-b32', model_name: 'CLIP ViT-B/32', review_mode: 'single', ready: true, state: 'Ready', reasons: [] },
        });
      }
      if (url.includes('/api/ai/models/multi-model-vision/download')) {
        downloadCalls.push(url);
        return jsonResp({
          download: {
            pack_id: 'multi-model-vision',
            state: 'Downloading',
            current_file: 'qwen.gguf',
            file_index: 1,
            file_count: 6,
            bytes_received: 1000,
            bytes_total: 17000000000,
            percent: 1,
            speed_bps: 1000,
            retries: 0,
            error: null,
          },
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
          profile: 'default',
          settings: {
            model_folder: 'D:\\Models',
            selected_tagger: 'clip-vit-b32',
            review_mode: 'selective',
            use_vision_for_faces: true,
            combine_adult_with_clip: true,
            prefer_gpu: true,
          },
          installed_models_bytes: 89000000,
          vision_runtime_available: true,
          hardware: {
            gpus: [{ name: 'NVIDIA GeForce RTX 5090', vram_total_mb: 32607, vram_free_mb: 29000 }],
            system_ram_total_mb: 65536,
            model_disk_free_mb: 500000,
            recommended_pack: 'clip-vit-b32',
            recommended_review_mode: 'selective',
            recommended_use_vision_for_faces: false,
            recommendation_note: 'CLIP tagging is recommended on this GPU.',
            setup_profiles: [],
          },
          packs: [clipPack, missingVisionPack],
          downloads: {},
          updates_available_count: 2,
          active_readiness: { model_id: 'clip-vit-b32', model_name: 'CLIP ViT-B/32', review_mode: 'single', ready: true, state: 'Ready', reasons: [] },
        });
      }
      return jsonResp({ profile: 'default', epoch: 1, page: 1, page_size: 48, total: 0, total_pages: 1, items: [], facets: { formats: [], keywords: [], pending_tag_count: 0 } });
    });

    render(<App />);
    fireEvent.click(await screen.findByText('AI Settings'));
    await waitFor(() => expect(screen.getByTestId('ai-status-strip')).toBeInTheDocument());
    expect(screen.getByTestId('ai-status-gpu')).toHaveTextContent('RTX 5090');
    expect(screen.getByTestId('ai-status-packs')).toHaveTextContent('1 pack ready');
    expect(screen.getByTestId('ai-updates-available-pill')).toHaveTextContent('Updates available (2)');
    expect(screen.getByTestId('ai-settings-subtabs')).toBeInTheDocument();
    expect(screen.getByTestId('ai-settings-panel-tagging')).toBeInTheDocument();
    expect(screen.queryByTestId('ai-settings-panel-faces')).not.toBeInTheDocument();
    expect(screen.queryByText('How each feature uses these settings')).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId('ai-how-it-works-toggle'));
    expect(screen.getByText('How each feature uses these settings')).toBeInTheDocument();

    fireEvent.click(screen.getByTestId('ai-settings-tab-faces'));
    expect(screen.getByTestId('ai-settings-panel-faces')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Advanced Face & Hardware Pipeline/i }));
    expect(screen.getByText('Tilted & angled faces')).toBeInTheDocument();
    expect(screen.getByText('Detects ±40° and ±90° poses; slightly slower scan')).toBeInTheDocument();
    expect(screen.getByTestId('ai-review-preset-selective')).toHaveAttribute('aria-checked', 'true');
    fireEvent.click(screen.getByTestId('ai-review-preset-qwen_only'));
    await waitFor(() => expect(putBodies.some((b) => b.review_mode === 'qwen_only')).toBe(true));
    expect(screen.getByTestId('ai-vision-pack-warning')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('ai-download-vision-pack-btn'));
    await waitFor(() => expect(downloadCalls.length).toBe(1));

    fireEvent.click(screen.getByTestId('ai-settings-tab-tagging'));
    expect(screen.queryByTestId('ai-download-active-btn')).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId('ai-updates-available-pill'));
    expect(screen.getByTestId('ai-settings-panel-models')).toBeInTheDocument();
    expect(screen.getByTestId('ai-model-folder-input')).toBeInTheDocument();
    expect(screen.getByText('Local Model Packs (2)')).toBeInTheDocument();
  });

  it('shows an inline Download pack button when Vision Review is missing even if the runtime is also missing', async () => {
    const { AISettingsView } = await import('../components/AISettingsView');
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/api/ai/settings')) {
        return jsonResp({
          profile: 'default',
          settings: {
            model_folder: 'D:\\Models',
            selected_tagger: 'clip-vit-b32',
            review_mode: 'selective',
            use_vision_for_faces: true,
            prefer_gpu: true,
          },
          vision_runtime_available: false,
          hardware: { gpus: [], system_ram_total_mb: 16384, model_disk_free_mb: 50000, recommendation_note: 'ok', setup_profiles: [] },
          packs: [
            { id: 'clip-vit-b32', name: 'CLIP ViT-B/32', version: 'v1', installed_version: 'v1', family: 'tagger', tagger_category: 'general', tasks: ['visual_tagging'], purpose: 'Standard', best_use_case: 'General', license_name: 'MIT', bundled_eligible: true, approx_disk_mb: 89, approx_vram_mb: 550, approx_ram_mb: 900, component_models: [], ready: true, state: 'Ready', source_location: 'bundled', update_available: false, missing_files: [], corrupt_files: [], total_download_bytes: 89000000 },
            { id: 'multi-model-vision', name: 'Multi-model Vision Review', version: '0.15.3', installed_version: null, family: 'vision_review', tagger_category: 'review', tasks: ['vision_review'], purpose: '3-stage VLM', best_use_case: 'Grouping review', license_name: 'Apache-2.0', bundled_eligible: false, approx_disk_mb: 17400, approx_vram_mb: 10500, approx_ram_mb: 16384, component_models: [], ready: false, state: 'Not Installed', source_location: null, update_available: false, missing_files: ['qwen.gguf'], corrupt_files: [], total_download_bytes: 17000000000 },
          ],
          downloads: {},
          active_readiness: { model_id: 'clip-vit-b32', model_name: 'CLIP ViT-B/32', review_mode: 'single', ready: true, state: 'Ready', reasons: [] },
        });
      }
      return jsonResp({});
    });

    render(<AISettingsView profile="default" epoch={1} sources={[]} downloadUpdates={{}} />);
    await waitFor(() => expect(screen.getByTestId('ai-settings-tab-faces')).toBeInTheDocument());
    fireEvent.click(screen.getByTestId('ai-settings-tab-faces'));
    expect(screen.getByTestId('ai-vision-pack-warning')).toHaveTextContent('Multi-model weights are not installed yet');
    expect(screen.getByTestId('ai-download-vision-pack-btn')).toBeInTheDocument();
  });
});
