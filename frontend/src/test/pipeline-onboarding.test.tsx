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

describe('Library pipeline onboarding', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAllClientCaches();
    window.history.pushState({}, '', '/');
  });

  it('explains the three jobs and when to re-run them', async () => {
    const teachLabels: any[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return jsonResp({ pc_session: { profile: 'default', epoch: 1, superuser_initialized: false, superuser_unlocked: false } });
      }
      if (url.includes('/api/library/pipeline')) {
        return jsonResp({
          sources: 1, videos: 4, unscanned_faces: 2, unanalyzed: 1, actress_groups: 3,
          unnamed_groups: 2, pending_reviews: 1, teach_labels: 0, review_decisions: 0,
          pinned_anchors: 0, next_step: 'face_scan',
        });
      }
      if (url.includes('/api/sources')) {
        return jsonResp({ sources: [{ id: 1, path: 'D:\\Lib', name: 'Lib', status: 'online', video_count: 4, unreadable_count: 0 }] });
      }
      if (url.includes('/api/videos/unreadable')) return jsonResp({ items: [] });
      if (url.includes('/api/collections')) return jsonResp({ collections: [] });
      if (url.includes('/api/jobs')) return jsonResp({ jobs: [] });
      if (url.includes('/api/actresses/suggested-merges')) return jsonResp({ count: 0, items: [] });
      if (url.includes('/api/grouping/calibration/pairs')) {
        return jsonResp({
          pairs: [{
            video_a: 1, video_b: 2, filename_a: 'a.mp4', filename_b: 'b.mp4',
            actress_a: 7, actress_b: 8, name_a: 'Jane', name_b: 'Ann',
            crop_a: null, crop_b: null, score: 0.58,
          }],
        });
      }
      if (url.includes('/api/grouping/calibration/label') && init?.method === 'POST') {
        teachLabels.push(JSON.parse(String(init.body)));
        return jsonResp({ label: 'same' });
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
    fireEvent.click(await screen.findByRole('button', { name: /Folders/i }));
    expect(await screen.findByTestId('library-pipeline-guide')).toBeInTheDocument();
    expect(screen.getAllByText('Full Scan and Analyze').length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Folder Scan does not detect faces/).length).toBeGreaterThan(0);
    expect(await screen.findByTestId('library-pipeline-status')).toHaveTextContent('2 waiting for Face Scan');

    fireEvent.click(screen.getByRole('button', { name: /Actresses/i }));
    expect(await screen.findByTestId('help-auto-grouping')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('help-auto-grouping'));
    expect(await screen.findByTestId('help-auto-grouping-panel')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('teach-grouping-load'));
    expect(await screen.findByTestId('teach-grouping-pair')).toHaveTextContent('Jane');
    fireEvent.click(screen.getByRole('button', { name: 'Same person' }));
    await waitFor(() => expect(teachLabels).toHaveLength(1));
    expect(teachLabels[0].label).toBe('same');
  });
});
