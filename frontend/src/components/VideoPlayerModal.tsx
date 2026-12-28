import React, { useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { apiRequest, formatDuration, getApiBase, openLocalVideoNative, withIpcToken } from '../api/client';
import type { VideoItem } from '../types';

interface VideoPlayerModalProps {
  video: Pick<VideoItem, 'id' | 'title' | 'path' | 'duration' | 'playback_position_sec'>;
  onClose: () => void;
}

interface StreamUrlResponse {
  stream_token: string;
  direct_play_url: string | null;
  share_original_url: string;
  master_m3u8_url: string;
}

function absolutize(url: string): string {
  if (!url) return '';
  if (/^https?:\/\//i.test(url)) return withIpcToken(url);
  return withIpcToken(`${getApiBase()}${url.startsWith('/') ? url : `/${url}`}`);
}

export const VideoPlayerModal: React.FC<VideoPlayerModalProps> = ({ video, onClose }) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const tokenRef = useRef<string | null>(null);
  const lastSavedRef = useRef(0);
  const playbackStartedRef = useRef(false);
  const reachedResumeRef = useRef(false);
  const resumeAtRef = useRef(Number(video.playback_position_sec || 0));
  const [src, setSrc] = useState('');
  const [error, setError] = useState('');
  const [resumeAt, setResumeAt] = useState(Number(video.playback_position_sec || 0));
  const [ready, setReady] = useState(false);

  const saveProgress = async (position: number, duration?: number) => {
    if (!playbackStartedRef.current) return;
    if (position >= 5 || resumeAtRef.current < 5) reachedResumeRef.current = true;
    if (resumeAtRef.current >= 5 && position < 5 && !reachedResumeRef.current) return;
    try {
      await apiRequest(`/api/videos/${video.id}/playback`, {
        method: 'PUT',
        body: JSON.stringify({ position_sec: position, duration_sec: duration ?? video.duration ?? undefined }),
      });
    } catch {
      // Keep playback going even if a progress write fails.
    }
  };

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const detail = await apiRequest<{ video: VideoItem }>(`/api/videos/${video.id}`);
        if (!cancelled) {
          const nextResume = Number(detail.video.playback_position_sec || 0);
          resumeAtRef.current = nextResume;
          setResumeAt(nextResume);
        }
        const stream = await apiRequest<StreamUrlResponse>(`/api/videos/${video.id}/stream-url`, {
          method: 'POST',
          body: JSON.stringify({
            quality: 'native',
            codec: 'auto',
            supported_codecs: ['h264', 'hevc', 'av1'],
            container: 'fmp4',
            for_share: false,
          }),
        });
        if (cancelled) return;
        tokenRef.current = stream.stream_token;
        const playUrl = stream.direct_play_url || stream.share_original_url;
        setSrc(absolutize(playUrl));
      } catch (err: any) {
        if (!cancelled) setError(err?.message || 'Could not start playback');
      }
    })();
    return () => {
      cancelled = true;
      const el = videoRef.current;
      if (el) void saveProgress(el.currentTime || 0, el.duration || undefined);
      const tok = tokenRef.current;
      if (tok) {
        void apiRequest(`/api/stream/${tok}/revoke`, { method: 'POST' }).catch(() => {});
      }
    };
  }, [video.id]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [onClose]);

  return (
    <div className="modal-backdrop" onClick={onClose} data-testid="pc-video-player">
      <div
        className="pc-video-player"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="pc-video-player-bar">
          <strong>{video.title}</strong>
          {resumeAt >= 5 && (
            <span className="pc-video-player-resume">Resume at {formatDuration(resumeAt)}</span>
          )}
          <button type="button" onClick={onClose} data-testid="pc-video-player-close">
            <X size={14} /> Close
          </button>
        </div>
        {error ? (
          <div className="panel panel-warn" style={{ margin: 16 }}>
            {error}
            <div style={{ marginTop: 10 }}>
              <button type="button" onClick={() => openLocalVideoNative(video.path).catch(() => {})}>
                Open in media player
              </button>
            </div>
          </div>
        ) : (
          <video
            ref={videoRef}
            src={src || undefined}
            controls
            autoPlay
            playsInline
            data-testid="pc-video-player-video"
            onLoadedMetadata={(e) => {
              const el = e.currentTarget;
              const target = resumeAtRef.current;
              if (target >= 5 && Number.isFinite(el.duration) && target < el.duration - 8) {
                el.currentTime = target;
              }
              playbackStartedRef.current = true;
              if (target < 5) reachedResumeRef.current = true;
              setReady(true);
            }}
            onTimeUpdate={(e) => {
              const el = e.currentTarget;
              const now = Date.now();
              if (now - lastSavedRef.current < 5000) return;
              lastSavedRef.current = now;
              void saveProgress(el.currentTime || 0, el.duration || undefined);
            }}
            onPause={(e) => {
              const el = e.currentTarget;
              void saveProgress(el.currentTime || 0, el.duration || undefined);
            }}
            onSeeked={(e) => {
              const el = e.currentTarget;
              void saveProgress(el.currentTime || 0, el.duration || undefined);
            }}
            onEnded={(e) => {
              const el = e.currentTarget;
              void saveProgress(el.duration || 0, el.duration || undefined);
            }}
            onError={() => setError('This video could not be played in the app. Open it in the PC media player instead.')}
          />
        )}
        {!ready && !error && <div className="pc-video-player-loading">Preparing playback…</div>}
      </div>
    </div>
  );
};
