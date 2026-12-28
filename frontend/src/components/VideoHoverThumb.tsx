import React, { useRef, useState } from 'react';
import { Film } from 'lucide-react';
import { apiRequest, assetUrl } from '../api/client';
import type { ProfileId, VideoItem } from '../types';

const scrubCache = new Map<number, string[]>();

export const VideoHoverThumb: React.FC<{
  video: VideoItem;
  profile: ProfileId;
  onOpen: () => void;
}> = ({ video, profile, onOpen }) => {
  const [frameRel, setFrameRel] = useState<string | null>(video.thumbnail_rel);
  const framesRef = useRef<string[]>(video.thumbnail_rel ? [video.thumbnail_rel] : []);

  const ensureFrames = async () => {
    const cached = scrubCache.get(video.id);
    if (cached) {
      framesRef.current = cached;
      return;
    }
    try {
      const res = await apiRequest<{ frames: Array<{ asset_rel: string }> }>(`/api/videos/${video.id}/scrub-frames`);
      const rels = (res.frames || []).map((f) => f.asset_rel).filter(Boolean);
      const next = rels.length ? rels : (video.thumbnail_rel ? [video.thumbnail_rel] : []);
      scrubCache.set(video.id, next);
      framesRef.current = next;
    } catch {
      framesRef.current = video.thumbnail_rel ? [video.thumbnail_rel] : [];
    }
  };

  return (
    <button
      className="video-card-thumb-btn"
      onClick={onOpen}
      title={`Open details: ${video.title}`}
      onMouseEnter={() => { void ensureFrames(); }}
      onMouseMove={(e) => {
        const frames = framesRef.current;
        if (frames.length <= 1) return;
        const rect = e.currentTarget.getBoundingClientRect();
        const ratio = rect.width > 0 ? (e.clientX - rect.left) / rect.width : 0;
        const idx = Math.max(0, Math.min(frames.length - 1, Math.floor(ratio * frames.length)));
        setFrameRel(frames[idx]);
      }}
      onMouseLeave={() => setFrameRel(video.thumbnail_rel)}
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
