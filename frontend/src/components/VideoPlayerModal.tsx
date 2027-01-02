import React, { useEffect, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'motion/react';
import { X } from 'lucide-react';
import { EASE_OUT, MOTION } from '../motion';
import { apiRequest, formatDuration, getApiBase, getClientSession, openLocalVideoNative, withIpcToken } from '../api/client';
import { pcStreamRequest, webViewCanDirectPlay } from '../playback';
import type { VideoItem } from '../types';

interface VideoPlayerModalProps {
  video: Pick<VideoItem, 'id' | 'title' | 'path' | 'duration' | 'playback_position_sec' | 'video_codec'>;
  onClose: () => void;
}

interface StreamUrlResponse {
  stream_token: string;
  direct_play_url: string | null;
  share_original_url: string;
  master_m3u8_url: string;
  codec?: string;
  force_hls?: boolean;
}

let activePlaybackFlush: (() => Promise<void>) | null = null;

/** Save the open player's position before its profile is locked. Never delays the lock by more than a second. */
export async function flushActivePlayback(): Promise<void> {
  if (!activePlaybackFlush) return;
  await Promise.race([
    activePlaybackFlush(),
    new Promise<void>((resolve) => { window.setTimeout(resolve, 1000); }),
  ]);
}

type PlayMode = 'direct' | 'hls';
type HlsHandle = { destroy: () => void };

function absolutize(url: string): string {
  if (!url) return '';
  if (/^https?:\/\//i.test(url)) return withIpcToken(url);
  return withIpcToken(`${getApiBase()}${url.startsWith('/') ? url : `/${url}`}`);
}

const HLS_NOTE = 'Playing through a local HLS stream so watch progress stays in vHotpot.';
const FAIL_NOTE = 'This video could not be played in the app. Open it in the PC media player instead.';

export const VideoPlayerModal = React.forwardRef<HTMLDivElement, VideoPlayerModalProps>(({ video, onClose }, ref) => {
  const reduceMotion = useReducedMotion();
  const videoRef = useRef<HTMLVideoElement>(null);
  const hlsRef = useRef<HlsHandle | null>(null);
  const tokenRef = useRef<string | null>(null);
  const lastSavedRef = useRef(0);
  const playbackStartedRef = useRef(false);
  const reachedResumeRef = useRef(false);
  const resumeAtRef = useRef(Number(video.playback_position_sec || 0));
  const modeRef = useRef<PlayMode>('direct');
  const hlsTriedRef = useRef(false);
  const failedRef = useRef(false);
  const aliveRef = useRef(true);
  const sessionRef = useRef(getClientSession());
  const [mode, setMode] = useState<PlayMode>('direct');
  const [error, setError] = useState('');
  const [note, setNote] = useState('');
  const [resumeAt, setResumeAt] = useState(Number(video.playback_position_sec || 0));
  const [ready, setReady] = useState(false);

  const saveProgress = async (position: number, duration?: number) => {
    if (!playbackStartedRef.current) return;
    if (position >= 5 || resumeAtRef.current < 5) reachedResumeRef.current = true;
    if (resumeAtRef.current >= 5 && position < 5 && !reachedResumeRef.current) return;
    const pinned = sessionRef.current;
    const live = getClientSession();
    if (live.profile !== pinned.profile || live.epoch !== pinned.epoch) return;
    try {
      await apiRequest(`/api/videos/${video.id}/playback`, {
        method: 'PUT',
        skipEpochHeaders: true,
        headers: {
          'X-VHotpot-Profile': pinned.profile,
          'X-VHotpot-Epoch': String(pinned.epoch),
        },
        body: JSON.stringify({ position_sec: position, duration_sec: duration ?? video.duration ?? undefined }),
      });
    } catch {
      // Keep playback going even if a progress write fails.
    }
  };

  const destroyHls = () => {
    if (hlsRef.current) {
      hlsRef.current.destroy();
      hlsRef.current = null;
    }
  };

  const revokeToken = (token: string | null) => {
    if (!token) return;
    void apiRequest(`/api/stream/${token}/revoke`, { method: 'POST' }).catch(() => {});
  };

  const attachSource = async (url: string, nextMode: PlayMode) => {
    const el = videoRef.current;
    destroyHls();
    modeRef.current = nextMode;
    setMode(nextMode);
    setError('');
    setReady(false);
    if (!el || !aliveRef.current) return;
    const nativeHls = el.canPlayType('application/vnd.apple.mpegurl') !== '';
    if (nextMode === 'hls' && !nativeHls) {
      const { default: Hls } = await import('hls.js');
      if (!aliveRef.current || videoRef.current !== el) return;
      if (Hls.isSupported()) {
        el.removeAttribute('src');
        const hls = new Hls({ enableWorker: false, capLevelToPlayerSize: true });
        hlsRef.current = hls;
        hls.on(Hls.Events.ERROR, (_event, data) => {
          if (data?.fatal) {
            failedRef.current = true;
            destroyHls();
            const tok = tokenRef.current;
            tokenRef.current = null;
            revokeToken(tok);
            setError(FAIL_NOTE);
          }
        });
        hls.loadSource(url);
        hls.attachMedia(el);
        return;
      }
    }
    el.src = url;
  };

  const openStream = async (forceHls: boolean, codec: string | null | undefined) => {
    const stream = await apiRequest<StreamUrlResponse>(`/api/videos/${video.id}/stream-url`, {
      method: 'POST',
      body: JSON.stringify(pcStreamRequest(codec, forceHls)),
    });
    if (!aliveRef.current) {
      revokeToken(stream.stream_token);
      return;
    }
    const previous = tokenRef.current;
    tokenRef.current = stream.stream_token;
    if (previous && previous !== stream.stream_token) revokeToken(previous);
    const wantsHls = forceHls || !stream.direct_play_url;
    const playUrl = wantsHls ? stream.master_m3u8_url : (stream.direct_play_url || stream.master_m3u8_url);
    if (wantsHls) {
      hlsTriedRef.current = true;
      modeRef.current = 'hls';
      setNote(HLS_NOTE);
    } else {
      modeRef.current = 'direct';
      setNote('');
    }
    await attachSource(absolutize(playUrl), wantsHls ? 'hls' : 'direct');
  };

  const codecRef = useRef<string | null>(video.video_codec || null);
  const closingRef = useRef(false);
  const savedOnCloseRef = useRef(false);
  const handleCloseRef = useRef<() => void>(() => {});

  useEffect(() => {
    let cancelled = false;
    aliveRef.current = true;
    sessionRef.current = getClientSession();
    hlsTriedRef.current = false;
    failedRef.current = false;
    closingRef.current = false;
    savedOnCloseRef.current = false;
    playbackStartedRef.current = false;
    reachedResumeRef.current = false;
    codecRef.current = video.video_codec || null;
    const flush = async () => {
      const el = videoRef.current;
      if (!el) return;
      el.pause();
      await saveProgress(el.currentTime || 0, el.duration || undefined);
    };
    activePlaybackFlush = flush;
    (async () => {
      try {
        const detail = await apiRequest<{ video: VideoItem }>(`/api/videos/${video.id}`);
        if (cancelled) return;
        const nextResume = Number(detail.video.playback_position_sec || 0);
        resumeAtRef.current = nextResume;
        setResumeAt(nextResume);
        const codec = detail.video.video_codec || video.video_codec || null;
        codecRef.current = codec;
        const startWithHls = !webViewCanDirectPlay(codec);
        await openStream(startWithHls, codec);
      } catch (err: any) {
        if (!cancelled) {
          failedRef.current = true;
          setError(err?.message || 'Could not start playback');
        }
      }
    })();
    return () => {
      cancelled = true;
      aliveRef.current = false;
      if (activePlaybackFlush === flush) activePlaybackFlush = null;
      const el = videoRef.current;
      if (el && !savedOnCloseRef.current) void saveProgress(el.currentTime || 0, el.duration || undefined);
      destroyHls();
      const tok = tokenRef.current;
      tokenRef.current = null;
      revokeToken(tok);
    };
  }, [video.id]);

  const handleClose = () => {
    if (closingRef.current) return;
    closingRef.current = true;
    savedOnCloseRef.current = true;
    const el = videoRef.current;
    if (el) {
      void saveProgress(el.currentTime || 0, el.duration || undefined).finally(() => {
        if (aliveRef.current) onClose();
      });
    } else {
      onClose();
    }
  };
  handleCloseRef.current = handleClose;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        handleCloseRef.current();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, []);

  const handleMediaError = () => {
    if (failedRef.current) return;
    if (modeRef.current === 'direct' && !hlsTriedRef.current) {
      hlsTriedRef.current = true;
      const el = videoRef.current;
      const live = el && Number.isFinite(el.currentTime) ? el.currentTime : 0;
      if (live > 0) {
        resumeAtRef.current = live;
        setResumeAt(live);
      }
      const codec = codecRef.current || video.video_codec || null;
      void openStream(true, codec).catch((err: any) => {
        failedRef.current = true;
        setError(err?.message || FAIL_NOTE);
      });
      return;
    }
    failedRef.current = true;
    setError(FAIL_NOTE);
  };

  const openExternal = () => {
    const el = videoRef.current;
    if (el) void saveProgress(el.currentTime || 0, el.duration || undefined);
    void openLocalVideoNative(video.path).catch((err: any) => {
      setError(err?.message || 'Could not open video in local media player');
    });
  };

  return (
    <motion.div
      ref={ref}
      className="modal-backdrop"
      onClick={handleClose}
      data-testid="pc-video-player"
      data-playback-mode={error ? 'failed' : mode}
      initial={reduceMotion ? false : { opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={reduceMotion ? undefined : { opacity: 0 }}
      transition={{ duration: reduceMotion ? 0 : 0.2, ease: EASE_OUT }}
    >
      <motion.div
        className="pc-video-player"
        onClick={(e) => e.stopPropagation()}
        initial={reduceMotion ? false : { opacity: 0, y: 12, scale: 0.98 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        exit={reduceMotion ? undefined : { opacity: 0, y: 8, scale: 0.985 }}
        transition={{ duration: reduceMotion ? 0 : MOTION.modal, ease: EASE_OUT }}
      >
        <div className="pc-video-player-bar">
          <strong>{video.title}</strong>
          {resumeAt >= 5 && (
            <span className="pc-video-player-resume">Resume at {formatDuration(resumeAt)}</span>
          )}
          <button type="button" data-testid="pc-open-external-player" onClick={openExternal}>
            Open in media player
          </button>
          <button type="button" onClick={handleClose} data-testid="pc-video-player-close">
            <X size={14} /> Close
          </button>
        </div>
        {note && !error && (
          <div className="pc-video-player-note" data-testid="pc-hls-note">{note}</div>
        )}
        {error ? (
          <div className="panel panel-warn" style={{ margin: 16 }} data-testid="pc-video-player-error">
            {error}
          </div>
        ) : (
          <video
            ref={videoRef}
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
            onError={handleMediaError}
          />
        )}
        {!ready && !error && <div className="pc-video-player-loading">Preparing playback…</div>}
      </motion.div>
    </motion.div>
  );
});
