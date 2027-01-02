import React from 'react';
import { Eye, EyeOff, PanelRight, Play, Star } from 'lucide-react';
import { assetUrl, formatDuration, sheetImageUrl, stillImageUrl } from '../api/client';
import { RATING_OPTIONS, type ProfileId, type VideoItem } from '../types';
import { VideoHoverThumb } from './VideoHoverThumb';
import { WatchProgressBar } from './WatchProgressBar';

export interface VideoCardProps {
  video: VideoItem;
  profile: ProfileId;
  viewMode: string;
  selected: boolean;
  focused: boolean;
  onHover: (id: number | null) => void;
  onOpen: (id: number) => void;
  onOpenSheet: (video: VideoItem) => void;
  onOpenActress: (actressId: number) => void;
  onPlay: (video: VideoItem) => void;
  onQuickView: (id: number) => void;
  onToggleSelect: (video: VideoItem, checked: boolean, shiftKey: boolean) => void;
  onRate: (id: number, rating: string) => void;
  onToggleWatched: (video: VideoItem) => void;
}

export const VideoCard = React.memo(function VideoCard({
  video: v,
  profile,
  viewMode,
  selected,
  focused,
  onHover,
  onOpen,
  onOpenSheet,
  onOpenActress,
  onPlay,
  onQuickView,
  onToggleSelect,
  onRate,
  onToggleWatched,
}: VideoCardProps) {
  return (
    <article
      className={`${viewMode === 'list' ? 'video-list-row' : 'video-card'}${selected ? ' is-selected' : ''}${focused ? ' is-focused' : ''}`}
      data-testid={`video-card-${v.id}`}
      tabIndex={0}
      aria-selected={selected}
      onMouseEnter={() => onHover(v.id)}
      onMouseLeave={() => onHover(null)}
      onFocus={() => onHover(v.id)}
    >
      <div className={v.has_sheet || v.has_still ? 'video-card-media' : 'video-card-media is-single'}>
        <label className="video-select-check" onClick={(e) => e.stopPropagation()}>
          <input
            type="checkbox"
            className="checkbox-native"
            checked={selected}
            aria-label={`Select ${v.title}`}
            onChange={(e) => {
              const shiftKey = e.nativeEvent instanceof MouseEvent && (e.nativeEvent as MouseEvent).shiftKey;
              onToggleSelect(v, e.target.checked, shiftKey);
            }}
          />
        </label>
        <div className="video-card-thumb-wrap">
          <VideoHoverThumb video={v} profile={profile} onOpen={() => onOpen(v.id)} />
          <span className="media-chip">{formatDuration(v.duration)}</span>
          {v.watched && <span className="media-chip-watched">Watched</span>}
          <WatchProgressBar video={v} />
        </div>

        {(v.has_sheet || v.has_still) && (
          <button
            className="video-card-still-btn"
            onClick={() => onOpenSheet(v)}
            title={v.has_sheet ? 'Open screenshot sheet' : 'Open accompanying screenshot'}
          >
            {v.has_sheet ? (
              <img
                src={v.sheet_preview_rel ? assetUrl(profile, v.sheet_preview_rel, v.updated_at) : sheetImageUrl(v.id, true, false, v.updated_at)}
                alt="Screenshot sheet preview"
                className="is-sheet-preview"
                loading="lazy"
                decoding="async"
              />
            ) : (
              <img src={stillImageUrl(v.id, v.updated_at)} alt="Accompanying screenshot" loading="lazy" decoding="async" />
            )}
            <span className="media-chip" style={{ fontSize: 10 }}>
              {v.has_sheet ? 'Sheet' : 'Still'}
            </span>
          </button>
        )}
      </div>

      <div className="video-card-body">
        <button type="button" className="video-card-title" title={v.title} onClick={() => onOpen(v.id)}>
          {v.title}
        </button>
        {v.title !== v.filename && <div className="video-card-filename" title={v.path}>{v.filename}</div>}
        <div className="video-card-meta">
          <span className="badge">{v.res_bucket.toUpperCase()}</span>
          <span className="badge">{v.ext.toUpperCase()}</span>
          {v.primary_actress_name && (
            <button
              className="badge"
              style={{ cursor: 'pointer' }}
              onClick={() => v.primary_actress_id && onOpenActress(v.primary_actress_id)}
            >
              {v.primary_actress_name}
            </button>
          )}
        </div>
        <div className="video-card-actions" data-testid={`video-hover-actions-${v.id}`}>
          <button
            className="video-play"
            title={v.playback_position_sec && v.playback_position_sec >= 5 ? `Resume at ${formatDuration(v.playback_position_sec)}` : 'Play video'}
            onClick={() => onPlay(v)}
          >
            <Play size={13} fill="currentColor" />
            {(v.playback_position_sec ?? 0) >= 5 ? 'Resume' : 'Play'}
          </button>
          <label className="video-rating" title={v.rating || 'Rate video (1–4)'}>
            <Star size={15} fill={v.rating ? 'currentColor' : 'none'} />
            {v.rating && <span>{v.rating}</span>}
            <select
              aria-label={`Rate ${v.title}`}
              value={v.rating ?? ''}
              onChange={(e) => onRate(v.id, e.target.value)}
            >
              <option value="">Unrated</option>
              {RATING_OPTIONS.map((rating) => <option key={rating} value={rating}>{rating}</option>)}
            </select>
          </label>
          <button
            className="btn-quiet"
            title={v.watched ? 'Mark unwatched' : 'Mark watched'}
            aria-label={v.watched ? 'Mark unwatched' : 'Mark watched'}
            onClick={() => onToggleWatched(v)}
          >
            {v.watched ? <Eye size={16} /> : <EyeOff size={16} />}
          </button>
          <button className="btn-quiet" aria-label="Quick view" title="Quick view (Enter)" onClick={() => onQuickView(v.id)}>
            <PanelRight size={16} />
          </button>
        </div>
      </div>
    </article>
  );
});
