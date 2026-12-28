import React, { useEffect, useState } from 'react';
import { Maximize2, Play, X } from 'lucide-react';
import { apiRequest, assetUrl, formatDuration } from '../api/client';
import { RATING_OPTIONS, type ProfileId, type RatingValue, type VideoDetail } from '../types';

export const VideoQuickDrawer: React.FC<{
  videoId: number;
  profile: ProfileId;
  onClose: () => void;
  onExpand: () => void;
  onPlay: () => void;
  onMutated: () => void;
}> = ({ videoId, profile, onClose, onExpand, onPlay, onMutated }) => {
  const [video, setVideo] = useState<VideoDetail | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    setVideo(null);
    setError('');
    apiRequest<{ video: VideoDetail }>(`/api/videos/${videoId}`)
      .then((res) => { if (!cancelled) setVideo(res.video); })
      .catch((err) => { if (!cancelled) setError(err?.message || 'Could not load video'); });
    return () => { cancelled = true; };
  }, [videoId]);

  const patch = async (body: Record<string, unknown>) => {
    await apiRequest(`/api/videos/${videoId}`, { method: 'PATCH', body: JSON.stringify(body) });
    const res = await apiRequest<{ video: VideoDetail }>(`/api/videos/${videoId}`);
    setVideo(res.video);
    onMutated();
  };

  return (
    <aside className="video-quick-drawer" data-testid="video-quick-drawer" role="dialog" aria-label="Quick view">
      <div className="video-quick-drawer-head">
        <strong>{video?.title || 'Quick view'}</strong>
        <div style={{ display: 'flex', gap: 6 }}>
          <button onClick={onExpand} title="Open full details"><Maximize2 size={14} /> Full details</button>
          <button className="btn-quiet" onClick={onClose} aria-label="Close quick view"><X size={16} /></button>
        </div>
      </div>
      {error && <div className="panel panel-warn">{error}</div>}
      {video && (
        <>
          {video.thumbnail_rel && (
            <img className="video-quick-drawer-thumb" src={assetUrl(profile, video.thumbnail_rel, video.updated_at)} alt={video.title} />
          )}
          <div className="video-card-filename">{video.filename}</div>
          <div className="video-card-meta">
            <span className="badge">{formatDuration(video.duration)}</span>
            <span className="badge">{video.res_bucket.toUpperCase()}</span>
            {video.primary_actress_name && <span className="badge">{video.primary_actress_name}</span>}
          </div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 10 }}>
            <button className="btn-primary" onClick={onPlay}><Play size={14} /> Play</button>
            <button onClick={() => patch({ watched: !video.watched })}>{video.watched ? 'Mark unwatched' : 'Mark watched'}</button>
          </div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 10 }}>
            {RATING_OPTIONS.map((rating) => (
              <button
                key={rating}
                className={video.rating === rating ? 'btn-primary' : ''}
                onClick={() => patch({ rating: rating as RatingValue })}
              >
                {rating}
              </button>
            ))}
          </div>
          <div style={{ marginTop: 12, display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {(video.tags || []).slice(0, 8).map((tag) => (
              <span key={tag.tag} className="badge">{tag.tag}</span>
            ))}
          </div>
        </>
      )}
    </aside>
  );
};
