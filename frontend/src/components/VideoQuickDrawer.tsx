import React, { useEffect, useRef, useState } from 'react';
import { Grid, Maximize2, Play, X } from 'lucide-react';
import { apiRequest, assetUrl, formatDuration } from '../api/client';
import { RATING_OPTIONS, type ProfileId, type RatingValue, type VideoDetail } from '../types';

export const VideoQuickDrawer: React.FC<{
  videoId: number;
  profile: ProfileId;
  onClose: () => void;
  onExpand: () => void;
  onPlay: (video?: VideoDetail) => void;
  onOpenSheet?: (video: VideoDetail) => void;
  onMutated: () => void;
}> = ({ videoId, profile, onClose, onExpand, onPlay, onOpenSheet, onMutated }) => {
  const [video, setVideo] = useState<VideoDetail | null>(null);
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const activeKeyRef = useRef(`${profile}:${videoId}`);
  activeKeyRef.current = `${profile}:${videoId}`;

  useEffect(() => {
    let cancelled = false;
    setVideo(null);
    setError('');
    setSaving(false);
    apiRequest<{ video: VideoDetail }>(`/api/videos/${videoId}`)
      .then((res) => { if (!cancelled) setVideo(res.video); })
      .catch((err) => { if (!cancelled) setError(err?.message || 'Could not load video'); });
    return () => { cancelled = true; };
  }, [videoId, profile]);

  const patch = async (body: Record<string, unknown>) => {
    if (saving) return;
    const reqKey = `${profile}:${videoId}`;
    setSaving(true);
    setError('');
    try {
      await apiRequest(`/api/videos/${videoId}`, { method: 'PATCH', body: JSON.stringify(body) });
      if (activeKeyRef.current !== reqKey) return;
      const res = await apiRequest<{ video: VideoDetail }>(`/api/videos/${videoId}`);
      if (activeKeyRef.current !== reqKey) return;
      setVideo(res.video);
      onMutated();
    } catch (err: any) {
      if (activeKeyRef.current !== reqKey) return;
      setError(err?.message || 'Could not update video');
    } finally {
      if (activeKeyRef.current === reqKey) setSaving(false);
    }
  };

  return (
    <>
      <div className="drawer-backdrop" onClick={onClose} aria-hidden="true" />
      <aside className="video-quick-drawer" data-testid="video-quick-drawer" role="dialog" aria-label="Quick view">
        <div className="video-quick-drawer-head">
          <strong>{video?.title || 'Quick view'}</strong>
          <div style={{ display: 'flex', gap: 6 }}>
            <button type="button" onClick={onExpand} title="Open full details"><Maximize2 size={14} /> Full details</button>
            <button type="button" className="btn-quiet" onClick={onClose} aria-label="Close quick view"><X size={16} /></button>
          </div>
        </div>
        {error && <div className="panel panel-danger" role="alert">{error}</div>}
        {video && (
          <>
            {video.thumbnail_rel && (
              <img className="video-quick-drawer-thumb" src={assetUrl(profile, video.thumbnail_rel, video.updated_at)} alt={video.title} />
            )}
            <div className="video-card-filename" title={video.path}>{video.filename}</div>
            <div className="video-card-meta">
              <span className="badge">{formatDuration(video.duration)}</span>
              <span className="badge">{video.res_bucket.toUpperCase()}</span>
              {video.primary_actress_name && <span className="badge">{video.primary_actress_name}</span>}
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 10 }}>
              <button type="button" className="btn-primary" onClick={() => onPlay(video)}><Play size={14} /> Play</button>
              {video.has_sheet && onOpenSheet && (
                <button type="button" onClick={() => onOpenSheet(video)}><Grid size={14} /> Open sheet</button>
              )}
              <button type="button" disabled={saving} onClick={() => void patch({ watched: !video.watched })}>
                {video.watched ? 'Mark unwatched' : 'Mark watched'}
              </button>
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 10 }}>
              {RATING_OPTIONS.map((rating) => {
                const active = video.rating === rating;
                return (
                  <button
                    key={rating}
                    type="button"
                    disabled={saving}
                    className={active ? 'btn-primary' : ''}
                    title={active ? `Click again to clear ${rating}` : `Rate ${rating}`}
                    onClick={() => void patch({ rating: active ? null : (rating as RatingValue) })}
                  >
                    {rating}
                  </button>
                );
              })}
            </div>
            {(video.tags || []).length > 0 && (
              <div style={{ marginTop: 12, display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                {(video.tags || []).slice(0, 10).map((tag) => (
                  <span key={tag.tag} className="badge">{tag.tag}</span>
                ))}
              </div>
            )}
          </>
        )}
      </aside>
    </>
  );
};
