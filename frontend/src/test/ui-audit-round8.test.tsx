import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, render, screen, fireEvent, waitFor } from '@testing-library/react';
import App from '../App';
import { AISettingsView } from '../components/AISettingsView';
import { JobStatusView } from '../components/JobStatusView';
import { VideoDetailView } from '../components/VideoDetailView';
import { clearAllClientCaches } from '../api/cache';
import { setClientSession } from '../api/client';

function jsonResp(data: any, status = 200) {
  return new Response(JSON.stringify(data), { status, headers: { 'Content-Type': 'application/json' } });
}

const clip = {
  id: 55, source_id: 1, filename: 'Sample.mp4', title: 'Sample 55', path: 'C:\\Videos\\Sample.mp4', ext: 'mp4',
  size_bytes: 1000, duration: 240, width: 1280, height: 720, video_codec: 'h264', audio_codec: 'aac',
  res_bucket: '720p', thumbnail_rel: null, thumbnail_locked: false, thumbnail_search_exhausted: false,
  playback_position_sec: 0, has_still: false, has_sheet: false, watched: false, rating: null,
  primary_actress_id: null, primary_actress_name: null, primary_actress_locked: false,
  tags: [], analyzed_models_used: [], cast_matches: [], thumbnail_candidates: [], rejected_tags: [], added_at: 1, updated_at: 1,
};

describe('Full-stack audit round 8 regressions', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
    setClientSession('default', 1);
    window.history.pushState({}, '', '/');
  });

  it('saves the playback position to Super User before locking it', async () => {
    setClientSession('superuser', 2);
    const calls: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'superuser', epoch: 2, superuser_initialized: true, superuser_unlocked: true } });
      }
      if (url.includes('/api/profiles/')) {
        calls.push('lock');
        return jsonResp({ profile: 'default', epoch: 3, superuser_initialized: true, superuser_unlocked: false });
      }
      if (url.includes('/playback') && init?.method === 'PUT') {
        const body = JSON.parse(String(init.body));
        calls.push(`${new Headers(init.headers).get('X-VHotpot-Profile')}:${body.position_sec}`);
        return jsonResp({});
      }
      if (url.includes('/stream-url')) {
        return jsonResp({ stream_token: 't', direct_play_url: 'http://127.0.0.1:18421/api/stream/t/direct', codec: 'h264' });
      }
      if (url.includes('/api/sources')) return jsonResp({ sources: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/videos/55')) return jsonResp({ video: clip });
      if (url.includes('/api/videos')) {
        return jsonResp({
          profile: 'superuser', epoch: 2, page: 1, page_size: 48, total: 1, total_pages: 1, items: [clip],
          facets: { formats: [], keywords: [], actresses: [], pending_tag_count: 0 },
        });
      }
      return jsonResp({});
    });
    render(<App />);
    fireEvent.click(await screen.findByTitle('Play video'));
    const el = await screen.findByTestId('pc-video-player-video') as HTMLVideoElement;
    Object.defineProperty(el, 'duration', { configurable: true, value: 240 });
    fireEvent.loadedMetadata(el);
    el.currentTime = 90;
    fireEvent.click(await screen.findByTestId('lock-superuser-btn'));
    await waitFor(() => expect(calls).toContain('lock'));
    expect(calls.indexOf('superuser:90')).toBeGreaterThanOrEqual(0);
    expect(calls.indexOf('superuser:90')).toBeLessThan(calls.indexOf('lock'));
    expect(calls.some((c) => c.startsWith('default:'))).toBe(false);
  });

  it('reads the video again after a save instead of during it', async () => {
    let finishPatch!: (r: Response) => void;
    let reads = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/videos/55') && init?.method === 'PATCH') {
        return new Promise<Response>((resolve) => { finishPatch = resolve; });
      }
      if (url.includes('/api/videos/55')) {
        reads += 1;
        return jsonResp({ video: reads === 1 ? clip : { ...clip, watched: true } });
      }
      if (url.includes('/api/actresses')) return jsonResp({ items: [] });
      return jsonResp({});
    });
    const view = (token: number) => (
      <VideoDetailView
        videoId={55} profile="default" epoch={1} refreshToken={token} onBack={() => {}} onOpenActress={() => {}}
        onOpenSheetInline={() => {}} onRequestDelete={() => {}} onMutated={() => {}}
      />
    );
    const { rerender } = render(view(0));
    fireEvent.click((await screen.findAllByRole('button', { name: /unwatched/i }))[0]);
    await waitFor(() => expect(finishPatch).toBeTruthy());
    rerender(view(1));
    await act(async () => { await Promise.resolve(); });
    expect(reads).toBe(1);
    await act(async () => { finishPatch(jsonResp({ video: { ...clip, watched: true } })); });
    await waitFor(() => expect(reads).toBe(2));
  });

  it('restores the last stored AI settings when a later save fails', async () => {
    const payload = (on: boolean) => ({
      settings: { model_folder: 'D:\\M', selected_tagger: 'clip-vit-b32', enable_folder_assisted_grouping: on },
      packs: [], downloads: {}, hardware: { gpus: [], max_vram_mb: 0 }, auto_check_due: false,
      active_readiness: { ready: true, model_name: 'CLIP', review_mode: 'selective', reasons: [] },
    });
    let puts = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/ai/settings') && init?.method === 'PUT') {
        puts += 1;
        return puts === 1 ? jsonResp(payload(false)) : jsonResp({ detail: 'disk full' }, 500);
      }
      if (url.includes('/api/ai/settings')) return jsonResp(payload(true));
      return jsonResp({});
    });
    render(<AISettingsView profile="default" epoch={1} sources={[]} downloadUpdates={{}} />);
    fireEvent.click(await screen.findByTestId('ai-settings-tab-faces'));
    const toggle = await screen.findByTestId('ai-folder-assisted-toggle') as HTMLInputElement;
    fireEvent.click(toggle);
    fireEvent.click(toggle);
    await waitFor(() => expect(puts).toBe(2));
    expect(await screen.findByText(/disk full/)).toBeInTheDocument();
    expect(toggle.checked).toBe(false);
  });

  it('sends one cancel request when Cancel is pressed twice', async () => {
    let cancels = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      cancels += 1;
      return jsonResp({});
    });
    const job: any = { id: 'j1', job_type: 'scan_full', status: 'running', stage: 'x', progress: 0.1, summary: {}, started_at: 1 };
    render(<JobStatusView profile="default" jobs={[job]} onRefresh={() => {}} />);
    const button = screen.getByRole('button', { name: 'Cancel' });
    fireEvent.click(button);
    expect(button).toBeDisabled();
    fireEvent.click(button);
    await waitFor(() => expect(button).not.toBeDisabled());
    expect(cancels).toBe(1);
  });
});
