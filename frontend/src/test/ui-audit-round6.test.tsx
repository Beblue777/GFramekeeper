import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { clearAllClientCaches, fetchCachedPage, getCachedPage, invalidateProfileCache, setCachedPage } from '../api/cache';
import { FoldersView } from '../components/FoldersView';
import { VideoQuickDrawer } from '../components/VideoQuickDrawer';

const apiRequestMock = vi.fn();
const apiRequestConditionalMock = vi.fn();

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    apiRequest: (...args: any[]) => apiRequestMock(...args),
    apiRequestConditional: (...args: any[]) => apiRequestConditionalMock(...args),
    pickFolderNative: vi.fn().mockResolvedValue(null),
    assetUrl: (p?: string | null) => p || '',
  };
});

describe('Round-6 UI audit fixes', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    clearAllClientCaches();
  });

  it('caches the fresh response after a 304-vs-invalidation race', async () => {
    const path = '/api/videos?page=1&page_size=24';
    const initial = { profile: 'default' as const, epoch: 1, items: [{ id: 1 }], total: 1, page: 1, page_size: 24, total_pages: 1 };
    const fresh = { profile: 'default' as const, epoch: 1, items: [{ id: 2 }], total: 1, page: 1, page_size: 24, total_pages: 1 };
    setCachedPage('default', 1, path, initial, 'etag-1');

    let calls = 0;
    apiRequestConditionalMock.mockImplementation(async () => {
      calls += 1;
      if (calls === 1) {
        invalidateProfileCache('default', true);
        return { notModified: true, data: undefined, etag: 'etag-1' };
      }
      return { notModified: false, data: fresh, etag: 'etag-2' };
    });

    const res = await fetchCachedPage('default', 1, path);
    expect(res.data.items).toEqual([{ id: 2 }]);
    expect(getCachedPage('default', 1, path)?.etag).toBe('etag-2');
    expect(getCachedPage('default', 1, path)?.data.items).toEqual([{ id: 2 }]);
  });

  it('refreshes LibraryPipelineGuide on FoldersView when refreshToken increments', async () => {
    apiRequestMock.mockImplementation(async (path: string) => {
      if (path.startsWith('/api/videos/unreadable')) return { items: [] };
      if (path.startsWith('/api/library/pipeline')) {
        return {
          sources: 1,
          videos: 10,
          unscanned_faces: 0,
          unanalyzed: 0,
          actress_groups: 2,
          unnamed_groups: 0,
          pending_reviews: 0,
          teach_labels: 6,
          review_decisions: 0,
          pinned_anchors: 0,
          next_step: 'ready',
        };
      }
      return {};
    });

    const { rerender } = render(
      <FoldersView
        profile="default"
        epoch={1}
        refreshToken={0}
        sources={[]}
        onSourcesChanged={vi.fn()}
        onRequestDelete={vi.fn()}
      />,
    );
    await waitFor(() => {
      expect(apiRequestMock.mock.calls.filter((c) => String(c[0]).startsWith('/api/library/pipeline')).length).toBe(1);
    });

    rerender(
      <FoldersView
        profile="default"
        epoch={1}
        refreshToken={1}
        sources={[]}
        onSourcesChanged={vi.fn()}
        onRequestDelete={vi.fn()}
      />,
    );
    await waitFor(() => {
      expect(apiRequestMock.mock.calls.filter((c) => String(c[0]).startsWith('/api/library/pipeline')).length).toBe(2);
    });
  });

  it('merges PATCH response directly in VideoQuickDrawer without a redundant GET', async () => {
    const baseVideo = {
      id: 42,
      title: 'Sample Video',
      filename: 'sample.mp4',
      watched: false,
      rating: null,
      duration: 180,
      res_bucket: '1080p',
      has_sheet: false,
      has_still: false,
      tags: [],
    };
    apiRequestMock.mockImplementation(async (path: string, opts?: any) => {
      if (opts?.method === 'PATCH') {
        return { video: { ...baseVideo, watched: true } };
      }
      return { video: baseVideo };
    });

    const onMutated = vi.fn();
    render(
      <VideoQuickDrawer
        videoId={42}
        profile="default"
        onClose={vi.fn()}
        onExpand={vi.fn()}
        onPlay={vi.fn()}
        onMutated={onMutated}
      />,
    );
    await screen.findByText('Sample Video');
    const getCallsBefore = apiRequestMock.mock.calls.filter((c) => !c[1]?.method).length;
    fireEvent.click(screen.getByRole('button', { name: /Mark watched/i }));
    await waitFor(() => expect(onMutated).toHaveBeenCalledTimes(1));
    const getCallsAfter = apiRequestMock.mock.calls.filter((c) => !c[1]?.method).length;
    expect(getCallsAfter).toBe(getCallsBefore);
  });

  it('still refreshes the catalogue if the quick drawer closes before PATCH returns', async () => {
    const baseVideo = {
      id: 42,
      title: 'Sample Video',
      filename: 'sample.mp4',
      watched: false,
      rating: null,
      duration: 180,
      res_bucket: '1080p',
      has_sheet: false,
      has_still: false,
      tags: [],
    };
    let finishPatch: (value: unknown) => void = () => {};
    apiRequestMock.mockImplementation(async (path: string, opts?: any) => {
      if (opts?.method === 'PATCH') {
        return await new Promise((resolve) => { finishPatch = resolve; });
      }
      return { video: baseVideo };
    });

    const onMutated = vi.fn();
    const view = render(
      <VideoQuickDrawer
        videoId={42}
        profile="default"
        onClose={vi.fn()}
        onExpand={vi.fn()}
        onPlay={vi.fn()}
        onMutated={onMutated}
      />,
    );
    await screen.findByText('Sample Video');
    fireEvent.click(screen.getByRole('button', { name: /Mark watched/i }));
    view.unmount();
    finishPatch({ video: { ...baseVideo, watched: true } });
    await waitFor(() => expect(onMutated).toHaveBeenCalledTimes(1));
  });
});
