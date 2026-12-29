import React, { useEffect, useRef, useState } from 'react';
import { Film } from 'lucide-react';
import { apiRequest, assetUrl } from '../api/client';
import type { ProfileId, VideoItem } from '../types';

const SCRUB_CACHE_MAX = 200;
const scrubCache = new Map<string, string[]>();
const scrubInFlight = new Map<string, Promise<string[]>>();
let scrubGeneration = 0;

/** Clear cached hover-scrub frames on profile switch/lock so paths never leak across profiles. */
export function clearScrubCache(): void {
  scrubGeneration += 1;
  scrubCache.clear();
  scrubInFlight.clear();
}

function setScrubCacheLRU(key: string, value: string[]): void {
  if (scrubCache.has(key)) scrubCache.delete(key);
  scrubCache.set(key, value);
  while (scrubCache.size > SCRUB_CACHE_MAX) {
    const oldest = scrubCache.keys().next().value;
    if (oldest === undefined) break;
    scrubCache.delete(oldest);
  }
}

export const VideoHoverThumb: React.FC<{
  video: VideoItem;
  profile: ProfileId;
  onOpen: () => void;
}> = ({ video, profile, onOpen }) => {
  const [frameRel, setFrameRel] = useState<string | null>(video.thumbnail_rel);
  const framesRef = useRef<string[]>(video.thumbnail_rel ? [video.thumbnail_rel] : []);
  const rectRef = useRef<{ left: number; width: number } | null>(null);
  const cacheKey = `${profile}:${video.id}:${video.updated_at ?? ''}`;
  const activeKeyRef = useRef(cacheKey);
  activeKeyRef.current = cacheKey;

  // Sync displayed thumbnail when video.thumbnail_rel refreshes or card switches videos.
  useEffect(() => {
    setFrameRel(video.thumbnail_rel);
    framesRef.current = video.thumbnail_rel ? [video.thumbnail_rel] : [];
    rectRef.current = null;
  }, [video.thumbnail_rel, video.id, profile]);

  const ensureFrames = async () => {
    const key = cacheKey;
    const cached = scrubCache.get(key);
    if (cached) {
      setScrubCacheLRU(key, cached);
      framesRef.current = cached;
      return;
    }
    let promise = scrubInFlight.get(key);
    if (!promise) {
      const gen = scrubGeneration;
      promise = apiRequest<{ frames: Array<{ asset_rel: string }> }>(`/api/videos/${video.id}/scrub-frames`)
        .then((res) => {
          const rels = (res.frames || []).map((f) => f.asset_rel).filter(Boolean);
          const next = rels.length ? rels : (video.thumbnail_rel ? [video.thumbnail_rel] : []);
          if (gen === scrubGeneration) setScrubCacheLRU(key, next);
          return next;
        })
        .catch(() => (video.thumbnail_rel ? [video.thumbnail_rel] : []))
        .finally(() => {
          if (gen === scrubGeneration) scrubInFlight.delete(key);
        });
      scrubInFlight.set(key, promise);
    }
    const next = await promise;
    if (activeKeyRef.current === key) {
      framesRef.current = next;
    }
  };

  return (
    <button
      type="button"
      className="video-card-thumb-btn"
      onClick={onOpen}
      title={`Open details: ${video.title}`}
      onMouseEnter={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        rectRef.current = { left: r.left, width: r.width };
        void ensureFrames();
      }}
      onMouseMove={(e) => {
        const frames = framesRef.current;
        if (frames.length <= 1) return;
        let rect = rectRef.current;
        if (!rect || rect.width <= 0) {
          const r = e.currentTarget.getBoundingClientRect();
          rect = { left: r.left, width: r.width };
          rectRef.current = rect;
        }
        const ratio = rect.width > 0 ? (e.clientX - rect.left) / rect.width : 0;
        const idx = Math.max(0, Math.min(frames.length - 1, Math.floor(ratio * frames.length)));
        setFrameRel(frames[idx]);
      }}
      onMouseLeave={() => {
        rectRef.current = null;
        setFrameRel(video.thumbnail_rel);
      }}
      data-testid={`video-scrub-${video.id}`}
    >
      {frameRel ? (
        <img src={assetUrl(profile, frameRel, video.updated_at)} alt={video.title} loading="lazy" decoding="async" />
      ) : (
        <div className="media-placeholder"><Film size={22} /><span>Thumbnail</span></div>
      )}
    </button>
  );
};
