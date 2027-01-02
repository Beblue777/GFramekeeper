import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft, Check, ChevronLeft, ChevronRight, Download, Eye, EyeOff, FolderOpen, Grid,
  Lock, Pencil, Play, Plus, RefreshCw, RotateCcw, Sparkles, Trash2, Unlock, UserCheck, X,
} from 'lucide-react';
import {
  apiRequest, assetUrl, downloadAuthenticatedAsset, formatBytes, formatDuration, openLocalVideoNative,
  openSheetViewerNative, sheetImageUrl, showInExplorerNative,
} from '../api/client';
import { RATING_OPTIONS, type ActressItem, type ProfileId, type RatingValue, type VideoDetail } from '../types';
import type { DeleteTarget } from './Modals';
import { VideoPlayerModal } from './VideoPlayerModal';
import { WatchProgressBar } from './WatchProgressBar';
import { AnimatePresence } from 'motion/react';
import { CopyButton } from './CopyButton';

type NoticeState = { kind: 'info' | 'success' | 'error'; text: string } | null;

const DetailSheetImage: React.FC<{
  video: VideoDetail;
  profile: ProfileId;
}> = ({ video, profile }) => {
  const previewSrc = video.sheet_preview_rel
    ? assetUrl(profile, video.sheet_preview_rel, video.updated_at)
    : sheetImageUrl(video.id, true, false, video.updated_at);
  const fullSrc = sheetImageUrl(video.id, false, false, video.updated_at);
  const [fullReady, setFullReady] = useState(false);
  const [previewFailed, setPreviewFailed] = useState(false);
  const [failed, setFailed] = useState(false);
  const fullRef = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    setFullReady(false);
    setPreviewFailed(false);
    setFailed(false);
    const img = fullRef.current;
    if (img && img.complete && img.naturalWidth > 0) {
      setFullReady(true);
    }
  }, [fullSrc, previewSrc]);

  if (failed) {
    return (
      <div className="media-placeholder detail-sheet-error">
        <span>Could not load screenshot sheet preview.</span>
      </div>
    );
  }

  return (
    <>
      {!previewFailed && (
        <img
          src={previewSrc}
          alt=""
          aria-hidden="true"
          className={`sheet-detail-preview${fullReady ? ' is-sheet-ready' : ''}`}
          decoding="async"
          onError={() => setPreviewFailed(true)}
        />
      )}
      <img
        ref={fullRef}
        src={fullSrc}
        alt="Screenshot sheet"
        className={`sheet-detail-full${fullReady ? ' is-sheet-ready' : ''}`}
        data-testid="detail-sheet-image"
        data-sheet-resolution={fullReady ? 'full' : 'loading'}
        decoding="async"
        onLoad={(e) => {
          if (e.currentTarget.naturalWidth > 0) {
            setFullReady(true);
            setFailed(false);
          }
        }}
        onError={() => setFailed(true)}
      />
    </>
  );
};

interface VideoDetailProps {
  videoId: number;
  profile: ProfileId;
  epoch: number;
  refreshToken?: number;
  prevVideoId?: number | null;
  nextVideoId?: number | null;
  positionLabel?: string;
  onNavigateVideo?: (videoId: number) => void;
  onBack: () => void;
  onOpenActress: (actressId: number) => void;
  onOpenSheetInline: (videoId: number, title: string) => void;
  onRequestDelete: (target: DeleteTarget) => void;
  onMutated: () => void;
}

export const VideoDetailView: React.FC<VideoDetailProps> = ({
  videoId,
  profile,
  epoch,
  refreshToken,
  prevVideoId,
  nextVideoId,
  positionLabel,
  onNavigateVideo,
  onBack,
  onOpenActress,
  onOpenSheetInline,
  onRequestDelete,
  onMutated,
}) => {
  const [video, setVideo] = useState<VideoDetail | null>(null);
  const [loadError, setLoadError] = useState('');
  const [heroError, setHeroError] = useState(false);
  const [actresses, setActresses] = useState<ActressItem[]>([]);
  const [actressQuery, setActressQuery] = useState('');
  const [actressSearchLoaded, setActressSearchLoaded] = useState(false);
  const [newTag, setNewTag] = useState('');
  const [busyMsg, setBusyMsg] = useState('');
  const [notice, setNotice] = useState<NoticeState>(null);
  const [playerOpen, setPlayerOpen] = useState(false);
  const [editingTitle, setEditingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState('');
  const loadSeqRef = useRef(0);
  const actressSeqRef = useRef(0);
  const metaSeqRef = useRef(0);
  const moveSeqRef = useRef(0);
  const [metaBusy, setMetaBusy] = useState(false);
  const [moveBusy, setMoveBusy] = useState(false);
  const suppressNextRefreshRef = useRef(false);
  const activeVideoIdRef = useRef(videoId);
  activeVideoIdRef.current = videoId;
  const aliveRef = useRef(true);
  const loadAbortRef = useRef<AbortController | null>(null);
  const loadingRef = useRef(false);
  const mutationsRef = useRef(0);
  const reloadAfterMutationRef = useRef(false);

  useEffect(() => {
    aliveRef.current = true;
    return () => {
      aliveRef.current = false;
      loadAbortRef.current?.abort();
    };
  }, []);

  const notifyMutated = () => {
    suppressNextRefreshRef.current = true;
    onMutated();
  };

  // A read that overlaps a write can return the old values, so drop it and read again afterwards.
  const beginMutation = () => {
    mutationsRef.current += 1;
    if (loadingRef.current) reloadAfterMutationRef.current = true;
    loadSeqRef.current += 1;
    loadAbortRef.current?.abort();
    loadingRef.current = false;
  };

  const endMutation = () => {
    mutationsRef.current -= 1;
    if (mutationsRef.current > 0 || !reloadAfterMutationRef.current) return;
    reloadAfterMutationRef.current = false;
    if (aliveRef.current) void load();
  };

  const load = async (targetId: number = activeVideoIdRef.current) => {
    loadAbortRef.current?.abort();
    const ac = new AbortController();
    loadAbortRef.current = ac;
    const seq = ++loadSeqRef.current;
    loadingRef.current = true;
    try {
      const res = await apiRequest<{ video: VideoDetail }>(`/api/videos/${targetId}`, { signal: ac.signal });
      if (!aliveRef.current || ac.signal.aborted || seq !== loadSeqRef.current || activeVideoIdRef.current !== targetId) return;
      setVideo(res.video);
      setLoadError('');
      setHeroError(false);
    } catch (e: any) {
      if (!aliveRef.current || ac.signal.aborted || seq !== loadSeqRef.current || activeVideoIdRef.current !== targetId) return;
      const msg = e?.message || 'Failed to load video';
      setLoadError(msg);
      setNotice({ kind: 'error', text: msg });
    } finally {
      if (seq === loadSeqRef.current) loadingRef.current = false;
    }
  };

  useEffect(() => {
    loadAbortRef.current?.abort();
    setVideo(null);
    setLoadError('');
    setHeroError(false);
    setEditingTitle(false);
    setTitleDraft('');
    setNotice(null);
    setBusyMsg('');
    setNewTag('');
    setActressQuery('');
    setActressSearchLoaded(false);
    setPlayerOpen(false);
    void load(videoId);
  }, [videoId, profile, epoch]);

  const initialRefreshRef = useRef(refreshToken);
  useEffect(() => {
    if (refreshToken === undefined || refreshToken === initialRefreshRef.current) return;
    initialRefreshRef.current = refreshToken;
    if (suppressNextRefreshRef.current) {
      suppressNextRefreshRef.current = false;
      return;
    }
    if (mutationsRef.current > 0) {
      reloadAfterMutationRef.current = true;
      return;
    }
    void load();
  }, [refreshToken]);

  useEffect(() => {
    const seq = ++actressSeqRef.current;
    const timer = window.setTimeout(() => {
      const q = actressQuery.trim();
      const params = new URLSearchParams({ page: '1', page_size: '100' });
      if (q) params.set('q', q);
      apiRequest<{ items: ActressItem[] }>(`/api/actresses?${params.toString()}`)
        .then((res) => {
          if (seq !== actressSeqRef.current) return;
          setActresses(res.items || []);
          setActressSearchLoaded(true);
        })
        .catch(() => {
          if (seq !== actressSeqRef.current) return;
          setActressSearchLoaded(true);
        });
    }, actressQuery.trim() ? 180 : 0);
    return () => window.clearTimeout(timer);
  }, [actressQuery, profile, epoch]);

  const actressOptions = useMemo(() => {
    const byId = new Map<number, { id: number; label: string }>();
    if (video?.primary_actress_id != null) {
      byId.set(video.primary_actress_id, {
        id: video.primary_actress_id,
        label: video.primary_actress_name || `Unidentified #${video.primary_actress_id}`,
      });
    }
    if (video?.cast_matches) {
      for (const cm of video.cast_matches) {
        if (!byId.has(cm.actress_id)) {
          byId.set(cm.actress_id, { id: cm.actress_id, label: cm.name });
        }
      }
    }
    for (const a of actresses) {
      byId.set(a.id, { id: a.id, label: `${a.display_name} (${a.video_count})` });
    }
    return Array.from(byId.values());
  }, [actresses, video?.primary_actress_id, video?.primary_actress_name, video?.cast_matches]);

  if (!video) {
    return (
      <div className="content-scroll">
        <button type="button" onClick={onBack} data-testid="detail-back-btn">
          <ArrowLeft size={14} /> Back
        </button>
        {loadError ? (
          <div className="panel panel-danger" role="alert" style={{ marginTop: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
            <span>{loadError}</span>
            <button type="button" onClick={() => void load()}>
              <RefreshCw size={13} /> Retry
            </button>
          </div>
        ) : (
          <p style={{ color: 'var(--text-muted)', marginTop: 16 }}>Loading video details…</p>
        )}
      </div>
    );
  }

  const updateMeta = async (patch: Record<string, any>) => {
    const opVideoId = video.id;
    const seq = ++metaSeqRef.current;
    beginMutation();
    setMetaBusy(true);
    try {
      const res = await apiRequest<{ video: VideoDetail }>(`/api/videos/${opVideoId}`, {
        method: 'PATCH',
        body: JSON.stringify(patch),
      });
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId || seq !== metaSeqRef.current) return false;
      setVideo((prev) => (prev && prev.id === res.video.id ? { ...prev, ...res.video } : prev));
      setNotice(null);
      notifyMutated();
      return true;
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId || seq !== metaSeqRef.current) return false;
      setNotice({ kind: 'error', text: err?.message || 'Failed to update video' });
      return false;
    } finally {
      if (seq === metaSeqRef.current) setMetaBusy(false);
      endMutation();
    }
  };

  const handleResetProgress = async () => {
    const opVideoId = video.id;
    try {
      await apiRequest(`/api/videos/${opVideoId}/playback`, {
        method: 'PUT',
        body: JSON.stringify({ position_sec: 0, duration_sec: video.duration || undefined }),
      });
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'success', text: 'Playback progress reset.' });
      await load(opVideoId);
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) notifyMutated();
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || 'Could not reset playback progress' });
    }
  };

  const handleAddTag = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTag.trim()) return;
    const opVideoId = video.id;
    try {
      await apiRequest(`/api/videos/${opVideoId}/tags`, {
        method: 'POST',
        body: JSON.stringify({ tag: newTag.trim() }),
      });
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNewTag('');
      setNotice(null);
      await load(opVideoId);
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) notifyMutated();
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || 'Failed to add keyword' });
    }
  };

  const handleRemoveTag = async (tag: string) => {
    const opVideoId = video.id;
    try {
      await apiRequest(`/api/videos/${opVideoId}/tags?tag=${encodeURIComponent(tag)}`, { method: 'DELETE' });
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice(null);
      await load(opVideoId);
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) notifyMutated();
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || `Failed to remove keyword "${tag}"` });
    }
  };

  const handleRestoreTag = async (tag: string) => {
    const opVideoId = video.id;
    try {
      await apiRequest(`/api/videos/${opVideoId}/tags/restore?tag=${encodeURIComponent(tag)}`, { method: 'POST' });
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'success', text: `Restored tag "${tag}".` });
      await load(opVideoId);
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) notifyMutated();
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || `Failed to restore keyword "${tag}"` });
    }
  };

  const handleUnlockThumb = async () => {
    const opVideoId = video.id;
    try {
      await apiRequest(`/api/videos/${opVideoId}/thumbnails/select`, {
        method: 'POST',
        body: JSON.stringify({ unlock: true }),
      });
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'success', text: 'Automatic thumbnail selection unlocked.' });
      await load(opVideoId);
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) notifyMutated();
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || 'Failed to unlock automatic thumbnail' });
    }
  };

  const handleSaveTitle = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!titleDraft.trim()) return;
    const ok = await updateMeta({ title: titleDraft.trim() });
    if (ok) {
      setEditingTitle(false);
      setNotice({ kind: 'success', text: 'Title updated.' });
    }
  };

  const handleReanalyzeTags = async () => {
    const opVideoId = video.id;
    setBusyMsg('Re-analyzing tags with active model…');
    setNotice(null);
    try {
      const res = await apiRequest<{ models_used: string[]; applied_tags: string[] }>(
        `/api/videos/${opVideoId}/reanalyze-tags`,
        { method: 'POST' },
      );
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({
        kind: 'success',
        text: `Re-analyzed using ${res.models_used.join(' → ')} (${res.applied_tags.length} tags applied).`,
      });
      await load(opVideoId);
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) notifyMutated();
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || 'Re-analyze tags failed' });
    } finally {
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) setBusyMsg('');
    }
  };

  const handleFindBetterThumbs = async () => {
    const opVideoId = video.id;
    setBusyMsg('Sampling unexplored timeline positions…');
    setNotice(null);
    try {
      const res = await apiRequest<{ added_candidates: number; exhausted: boolean; message?: string }>(
        `/api/videos/${opVideoId}/thumbnails/find-better`,
        { method: 'POST' },
      );
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({
        kind: 'info',
        text: res.exhausted
          ? res.message || `Added ${res.added_candidates} candidates — timeline search is now exhausted.`
          : `Sampled ${res.added_candidates} new face thumbnail candidates.`,
      });
      await load(opVideoId);
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) notifyMutated();
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || 'Thumbnail search failed' });
    } finally {
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) setBusyMsg('');
    }
  };

  const handleSelectCandidate = async (candidateId: number) => {
    const opVideoId = video.id;
    try {
      await apiRequest(`/api/videos/${opVideoId}/thumbnails/select`, {
        method: 'POST',
        body: JSON.stringify({ candidate_id: candidateId }),
      });
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'success', text: 'Manual thumbnail saved and locked.' });
      await load(opVideoId);
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) notifyMutated();
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || 'Failed to select thumbnail candidate' });
    }
  };

  const handleResyncSidecars = async () => {
    const opVideoId = video.id;
    setBusyMsg('Scanning video folder for screenshot sheets…');
    setNotice(null);
    try {
      const res = await apiRequest<{ added: number; updated: number; total: number }>(
        `/api/videos/${opVideoId}/sidecars/resync`,
        { method: 'POST' },
      );
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({
        kind: 'success',
        text: `Folder media rescanned: ${res.total} image(s) matched (${res.added} new, ${res.updated} updated).`,
      });
      await load(opVideoId);
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) notifyMutated();
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || 'Could not rescan video folder' });
    } finally {
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) setBusyMsg('');
    }
  };

  const handleGenerateSheet = async () => {
    const opVideoId = video.id;
    setBusyMsg('Generating timestamped screenshot sheet…');
    setNotice(null);
    try {
      await apiRequest(`/api/videos/${opVideoId}/sheet/generate`, { method: 'POST' });
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'success', text: 'Screenshot sheet generated.' });
      await load(opVideoId);
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) notifyMutated();
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || 'Could not generate sheet' });
    } finally {
      if (aliveRef.current && activeVideoIdRef.current === opVideoId) setBusyMsg('');
    }
  };

  const handleOpenSheet = async () => {
    const opVideoId = video.id;
    const opTitle = video.title;
    try {
      const openedNative = await openSheetViewerNative(opVideoId, opTitle, profile, epoch);
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      if (!openedNative) {
        onOpenSheetInline(opVideoId, opTitle);
      }
    } catch {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      onOpenSheetInline(opVideoId, opTitle);
    }
  };

  const handleMoveActress = async (targetId: string) => {
    const opVideoId = video.id;
    const parsed = targetId === '' ? null : Number(targetId);
    const seq = ++moveSeqRef.current;
    beginMutation();
    setMoveBusy(true);
    try {
      await apiRequest(`/api/videos/${opVideoId}/move-actress`, {
        method: 'POST',
        body: JSON.stringify({ target_actress_id: parsed, separate_from_current: true }),
      });
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId || seq !== moveSeqRef.current) return;
      setNotice(null);
      await load(opVideoId);
      if (aliveRef.current && activeVideoIdRef.current === opVideoId && seq === moveSeqRef.current) notifyMutated();
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId || seq !== moveSeqRef.current) return;
      setNotice({ kind: 'error', text: err?.message || 'Failed to update primary actress' });
    } finally {
      if (seq === moveSeqRef.current) setMoveBusy(false);
      endMutation();
    }
  };

  const handlePlayLocal = () => {
    setPlayerOpen(true);
  };

  const handleOpenExternalPlayer = async () => {
    const opVideoId = video.id;
    try {
      await openLocalVideoNative(video.path);
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'info', text: 'Opening in local media player…' });
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || 'Could not open video in local player' });
    }
  };

  const handleShowInExplorer = async () => {
    const opVideoId = video.id;
    try {
      await showInExplorerNative(video.path);
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'info', text: 'Revealed file in Windows Explorer.' });
    } catch (err: any) {
      if (!aliveRef.current || activeVideoIdRef.current !== opVideoId) return;
      setNotice({ kind: 'error', text: err?.message || 'Could not reveal file in Windows Explorer' });
    }
  };

  const hasProgress = Boolean(video.playback_position_sec && video.playback_position_sec >= 5);
  const norm = (p: string | null | undefined) => (p || '').replace(/\\/g, '/').toLowerCase();
  const videoDir = norm(video.path).slice(0, Math.max(0, norm(video.path).lastIndexOf('/')));
  const isSheetInVideoFolder = Boolean(video.sheet_path && videoDir && norm(video.sheet_path).startsWith(`${videoDir}/`));
  const sheetBasename = video.sheet_path ? video.sheet_path.replace(/\\/g, '/').split('/').pop() : '';

  const noticeClass = notice?.kind === 'error'
    ? 'panel panel-danger'
    : notice?.kind === 'success'
      ? 'panel panel-success'
      : 'panel panel-notice';

  return (
    <div className="content-scroll">
      {/* Sticky Top Action Bar */}
      <div className="detail-topbar">
        <div className="detail-topbar-left">
          <button type="button" onClick={onBack} data-testid="detail-back-btn">
            <ArrowLeft size={14} /> Back
          </button>
          {onNavigateVideo && (prevVideoId != null || nextVideoId != null) && (
            <div className="detail-nav-group">
              <button
                type="button"
                className="btn-quiet"
                disabled={prevVideoId == null}
                onClick={() => prevVideoId != null && onNavigateVideo(prevVideoId)}
                aria-label="Previous video"
                title="Previous video"
              >
                <ChevronLeft size={15} />
              </button>
              {positionLabel && <span className="detail-nav-pos">{positionLabel}</span>}
              <button
                type="button"
                className="btn-quiet"
                disabled={nextVideoId == null}
                onClick={() => nextVideoId != null && onNavigateVideo(nextVideoId)}
                aria-label="Next video"
                title="Next video"
              >
                <ChevronRight size={15} />
              </button>
            </div>
          )}
        </div>
        <div className="detail-topbar-actions">
          <button
            type="button"
            className={video.watched ? 'btn-primary' : ''}
            onClick={() => void updateMeta({ watched: !video.watched })}
            disabled={metaBusy}
            title={video.watched ? 'Mark unwatched' : 'Mark watched'}
          >
            {video.watched ? <Eye size={14} /> : <EyeOff size={14} />}
            {video.watched ? 'Watched' : 'Unwatched'}
          </button>
          <button type="button" className="btn-primary" onClick={handlePlayLocal} data-testid="detail-play-btn">
            <Play size={14} /> {hasProgress ? `Resume ${formatDuration(video.playback_position_sec!)}` : 'Play'}
          </button>
          <button type="button" onClick={() => void handleOpenExternalPlayer()}>
            Open in media player
          </button>
          <button type="button" onClick={() => void handleShowInExplorer()}>
            <FolderOpen size={14} /> Show in Windows Explorer
          </button>
          <button
            type="button"
            className="btn-danger"
            onClick={() => onRequestDelete({ kind: 'video', videoId: video.id, title: video.title, pcPath: video.path })}
          >
            <Trash2 size={14} /> Delete video
          </button>
        </div>
      </div>

      {notice && (
        <div className={noticeClass} role={notice.kind === 'error' ? 'alert' : 'status'} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
          <span>{notice.text}</span>
          <button type="button" className="btn-quiet" style={{ padding: 2 }} onClick={() => setNotice(null)} aria-label="Dismiss notice">
            <X size={13} />
          </button>
        </div>
      )}
      {busyMsg && <div className="panel panel-warn">{busyMsg}</div>}

      {/* Full-width Title & File Bar */}
      <div className="detail-header">
        {editingTitle ? (
          <form onSubmit={handleSaveTitle} className="detail-title-edit">
            <input
              type="text"
              value={titleDraft}
              onChange={(e) => setTitleDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Escape') {
                  e.preventDefault();
                  e.stopPropagation();
                  setEditingTitle(false);
                }
              }}
              autoFocus
              aria-label="Edit display title"
            />
            <button type="submit" className="btn-primary"><Check size={14} /> Save</button>
            <button type="button" onClick={() => setEditingTitle(false)} aria-label="Cancel rename"><X size={14} /></button>
          </form>
        ) : (
          <div className="detail-title-row">
            <h1>{video.title}</h1>
            <button
              type="button"
              className="btn-quiet"
              title="Rename display title"
              aria-label="Rename display title"
              onClick={() => { setTitleDraft(video.title); setEditingTitle(true); }}
            >
              <Pencil size={14} />
            </button>
          </div>
        )}
        <div className="detail-file-bar">
          <div className="detail-file-path" title={video.path}>
            <span>Original file: <strong>{video.filename}</strong></span>
            <span className="detail-path-sub">Path: {video.path}</span>
          </div>
          <div className="detail-file-meta">
            <CopyButton
              value={video.path}
              idleLabel="Copy path"
              copiedLabel="Copied"
              className="btn-quiet"
              title="Copy file path"
              onCopied={() => setNotice({ kind: 'success', text: 'File path copied to clipboard.' })}
              onError={() => setNotice({ kind: 'error', text: 'Could not copy path to clipboard.' })}
            />
            <span className="badge">{formatDuration(video.duration)}</span>
            <span className="badge">{video.width && video.height ? `${video.width}×${video.height}` : video.res_bucket.toUpperCase()}</span>
            <span className="badge">{video.ext.toUpperCase()}</span>
            <span className="badge">{formatBytes(video.size_bytes)}</span>
          </div>
        </div>
      </div>

      <div className="detail-layout">
        {/* Left: Uncropped Main Hero Thumbnail + Screenshot Sheet + Face Candidates */}
        <div>
          <div className="panel" style={{ padding: 12, marginBottom: 14 }}>
            <div className="detail-card-head">
              <span>Main Video Thumbnail {video.thumbnail_locked ? '· Manual Lock' : '· Auto Selected'}</span>
              {hasProgress && (
                <button type="button" className="btn-quiet" style={{ fontSize: 11.5, padding: '2px 6px' }} onClick={() => void handleResetProgress()}>
                  <RotateCcw size={11} /> Reset progress
                </button>
              )}
            </div>
            <div className="detail-hero-stage" data-testid="detail-hero-stage" onClick={handlePlayLocal} style={{ cursor: 'pointer' }}>
              {video.thumbnail_rel && !heroError ? (
                <img
                  src={assetUrl(profile, video.thumbnail_rel, video.updated_at)}
                  alt={video.title}
                  onError={() => setHeroError(true)}
                />
              ) : (
                <div className="media-placeholder" style={{ height: 220 }}>
                  {heroError ? 'Could not load thumbnail' : 'No thumbnail'}
                </div>
              )}
              <div className="detail-hero-play-overlay" aria-hidden="true">
                <span className="detail-hero-play-pill"><Play size={20} /> {hasProgress ? `Resume ${formatDuration(video.playback_position_sec!)}` : 'Play'}</span>
              </div>
              <WatchProgressBar video={video} />
            </div>
          </div>

          {/* Screenshot Sheet */}
          <div className="detail-secondary-media-single">
            <div className="panel" style={{ padding: 12, marginBottom: 0, display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div className="detail-card-head">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <strong>Screenshot Sheet (Timeline Grid)</strong>
                  {video.has_sheet && (
                    <span className="badge badge-green" style={{ fontSize: 10.5 }}>
                      {isSheetInVideoFolder ? 'Folder Sheet' : 'Generated Sheet'}
                    </span>
                  )}
                </span>
                <span>{video.sheet_meta ? `${video.sheet_meta.panel_count} panels · ${video.sheet_meta.interval_sec}s` : (video.has_sheet ? 'on disk' : 'not generated')}</span>
              </div>
              {isSheetInVideoFolder && sheetBasename && (
                <div style={{ fontSize: 11, color: 'var(--text-muted)', wordBreak: 'break-all' }}>{sheetBasename}</div>
              )}
              <div className="detail-sheet-wrap">
                <div
                  className="detail-secondary-frame detail-sheet-frame"
                  onClick={() => video.has_sheet && void handleOpenSheet()}
                  style={{ cursor: video.has_sheet ? 'pointer' : 'default' }}
                  data-testid="detail-sheet-card"
                  title={video.has_sheet ? 'Open full-size Screenshot Sheet viewer' : undefined}
                >
                  {video.has_sheet ? (
                    <DetailSheetImage video={video} profile={profile} />
                  ) : (
                    <div className="media-placeholder">No screenshot sheet yet</div>
                  )}
                </div>
                {video.has_sheet && (
                  <span className="detail-sheet-hover-pill" aria-hidden="true">Click to open Viewer (Fit / 100%)</span>
                )}
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <button type="button" onClick={() => void handleGenerateSheet()} disabled={Boolean(busyMsg)}>
                  <Grid size={13} /> {video.has_sheet ? 'Regenerate sheet' : 'Generate sheet'}
                </button>
                <button type="button" onClick={() => void handleResyncSidecars()} disabled={Boolean(busyMsg)} title="Scan the video folder for an existing screenshot sheet">
                  <RefreshCw size={13} /> Scan folder media
                </button>
                {video.has_sheet && (
                  <>
                    <button type="button" className="btn-primary" onClick={() => void handleOpenSheet()} data-testid="detail-open-sheet-btn">
                      Viewer (Fit / 100%)
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        downloadAuthenticatedAsset(
                          sheetImageUrl(video.id, false, true),
                          `${video.title || `video_${video.id}`}_sheet.jpg`,
                        ).catch((err) => setNotice({ kind: 'error', text: err?.message || 'Export failed' }))
                      }
                    >
                      <Download size={13} /> Export
                    </button>
                  </>
                )}
              </div>
            </div>
          </div>

          {/* Alternate Face Thumbnail Candidates */}
          <div className="panel" style={{ marginTop: 14 }}>
            <div className="detail-card-head" style={{ marginBottom: 10 }}>
              <h3>Face Thumbnails ({video.thumbnail_candidates.length})</h3>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                {video.thumbnail_locked && (
                  <button type="button" onClick={() => void handleUnlockThumb()} disabled={Boolean(busyMsg)} title="Allow automatic thumbnail updates">
                    <Unlock size={13} /> Unlock auto
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => void handleFindBetterThumbs()}
                  disabled={video.thumbnail_search_exhausted || Boolean(busyMsg)}
                >
                  <Sparkles size={14} />
                  {video.thumbnail_search_exhausted ? 'Timeline search exhausted' : 'Find better face thumbnails'}
                </button>
              </div>
            </div>
            {video.thumbnail_candidates.length === 0 ? (
              <div className="media-placeholder" style={{ minHeight: 84, borderRadius: 10 }}>
                No alternate face candidates yet. Click &ldquo;Find better face thumbnails&rdquo; to sample more frames.
              </div>
            ) : (
              <div className="detail-thumb-grid">
                {video.thumbnail_candidates.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    disabled={Boolean(busyMsg)}
                    onClick={() => void handleSelectCandidate(c.id)}
                    className={`detail-thumb-candidate${c.is_selected ? ' is-selected' : ''}`}
                  >
                    <div className="detail-thumb-well">
                      <img
                        src={assetUrl(profile, c.asset_rel, video.updated_at)}
                        alt={`Candidate at ${c.timestamp_sec}s`}
                        loading="lazy"
                      />
                    </div>
                    <span className="detail-thumb-caption">
                      {formatDuration(c.timestamp_sec)} · {c.score.toFixed(2)} {c.is_selected ? '✓' : ''}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right: Sticky Watch Status, Rating, Keywords, Cast, Technical Specs */}
        <div className="detail-right-sticky">
          <div className="panel">
            <h3 style={{ marginBottom: 10 }}>Watch Status & Rating</h3>
            <div style={{ display: 'flex', gap: 8, marginBottom: 12, flexWrap: 'wrap', alignItems: 'center' }}>
              <button
                type="button"
                className={video.watched ? 'btn-primary' : ''}
                onClick={() => void updateMeta({ watched: !video.watched })}
                disabled={metaBusy}
              >
                {video.watched ? <Eye size={14} /> : <EyeOff size={14} />}
                {video.watched ? 'Watched' : 'Unwatched'}
              </button>
              {hasProgress && (
                <span className="badge">Paused at {formatDuration(video.playback_position_sec!)}</span>
              )}
            </div>
            <div className="detail-rating-pills">
              {RATING_OPTIONS.map((r) => (
                <button
                  key={r}
                  type="button"
                  className={video.rating === r ? 'btn-primary' : ''}
                  onClick={() => void updateMeta({ rating: video.rating === r ? null : (r as RatingValue) })}
                  disabled={metaBusy}
                >
                  {video.rating === r && <Check size={13} />} {r}
                </button>
              ))}
              <button
                type="button"
                className={video.rating === null ? 'btn-primary' : ''}
                onClick={() => void updateMeta({ rating: null })}
                disabled={metaBusy}
              >
                Unrated
              </button>
            </div>
          </div>

          {/* Keywords & Contextual Re-analyze Tags */}
          <div className="panel">
            <div className="detail-card-head" style={{ marginBottom: 10 }}>
              <h3>Keywords</h3>
              <button type="button" onClick={() => void handleReanalyzeTags()} disabled={Boolean(busyMsg)} data-testid="reanalyze-tags-btn">
                <RefreshCw size={13} /> Re-analyze tags
              </button>
            </div>
            {video.analyzed_models_used.length > 0 && (
              <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 8 }}>
                Last analyzed with: {video.analyzed_models_used.join(' → ')}
              </div>
            )}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 12 }}>
              {video.tags.map((t) => {
                const provClass = t.source === 'manual' ? 'tag-prov-user' : t.source === 'metadata' ? 'tag-prov-meta' : 'tag-prov-ai';
                const confStr = typeof t.confidence === 'number' ? ` · ${Math.round(t.confidence * 100)}%` : '';
                return (
                  <span
                    key={t.tag}
                    className={`badge ${provClass}`}
                    style={{ gap: 5, padding: '4px 8px' }}
                    title={`Source: ${t.source}${t.model_used ? ' (' + t.model_used + ')' : ''}${confStr}`}
                  >
                    {t.tag}
                    <span className="tag-prov-label">
                      {t.source === 'manual' ? 'user' : t.source === 'metadata' ? 'meta' : 'ai'}
                    </span>
                    <button
                      type="button"
                      className="btn-quiet"
                      style={{ padding: 0, marginLeft: 2 }}
                      onClick={() => void handleRemoveTag(t.tag)}
                      aria-label={`${t.source === 'manual' ? 'Remove' : 'Reject'} tag ${t.tag}`}
                      title={t.source === 'manual' ? 'Remove tag' : 'Reject detected tag (preserved on re-analysis)'}
                    >
                      <X size={11} />
                    </button>
                  </span>
                );
              })}
              {video.tags.length === 0 && <span style={{ color: 'var(--text-muted)', fontSize: 12.5 }}>No keywords yet.</span>}
            </div>
            <form onSubmit={handleAddTag} style={{ display: 'flex', gap: 6 }}>
              <input
                type="text"
                placeholder="Add manual keyword…"
                value={newTag}
                onChange={(e) => setNewTag(e.target.value)}
                style={{ flex: 1 }}
              />
              <button type="submit" disabled={!newTag.trim()}><Plus size={14} /> Add</button>
            </form>
            {video.rejected_tags && video.rejected_tags.length > 0 && (
              <div style={{ marginTop: 10, paddingTop: 10, borderTop: '1px solid var(--border-subtle)' }}>
                <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 6 }}>
                  Rejected tags (preserved on re-analysis — click to restore):
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                  {video.rejected_tags.map((rt) => (
                    <button
                      key={rt}
                      type="button"
                      onClick={() => void handleRestoreTag(rt)}
                      style={{ padding: '2px 8px', fontSize: 11.5, opacity: 0.78 }}
                      title={`Restore "${rt}"`}
                    >
                      <RotateCcw size={10} /> {rt}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Primary Actress & Local Cast Matches */}
          <div className="panel">
            <div className="detail-card-head" style={{ marginBottom: 10 }}>
              <h3>Primary Actress & Local Cast</h3>
              {video.primary_actress_locked && (
                <span className="badge" title="Manually locked primary actress">
                  <Lock size={11} /> Locked
                </span>
              )}
            </div>
            {video.primary_actress_id != null && !video.cast_matches.some((cm) => cm.actress_id === video.primary_actress_id) && (
              <div style={{ marginBottom: 10 }}>
                <button
                  type="button"
                  className="btn-quiet detail-cast-link"
                  onClick={() => onOpenActress(video.primary_actress_id!)}
                >
                  <UserCheck size={14} /> <strong>{video.primary_actress_name || `Unidentified #${video.primary_actress_id}`}</strong>
                  <span className="badge badge-green">Primary</span>
                </button>
              </div>
            )}
            <div style={{ marginBottom: 10 }}>
              <label style={{ fontSize: 12, color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>
                Primary Actress (at most one per video in browsing)
              </label>
              <input
                type="search"
                placeholder="Filter actresses by name or alias…"
                value={actressQuery}
                onChange={(e) => setActressQuery(e.target.value)}
                style={{ width: '100%', marginBottom: 4 }}
                aria-label="Filter actresses"
              />
              {actressQuery.trim() && actressSearchLoaded && (
                <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 4 }}>
                  {actresses.length === 0 ? 'No matching actresses found.' : `${actresses.length} matching actress${actresses.length === 1 ? '' : 'es'}`}
                </div>
              )}
              <select
                value={video.primary_actress_id ?? ''}
                onChange={(e) => void handleMoveActress(e.target.value)}
                disabled={moveBusy}
                style={{ width: '100%' }}
                aria-label="Primary actress"
              >
                <option value="">Uncredited</option>
                {actressOptions.map((a) => (
                  <option key={a.id} value={a.id}>{a.label}</option>
                ))}
              </select>
            </div>
            {video.cast_matches.length > 0 && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {video.cast_matches.map((cm) => (
                  <div key={cm.actress_id} className="detail-cast-row">
                    <button type="button" className="btn-quiet detail-cast-link" onClick={() => onOpenActress(cm.actress_id)}>
                      {cm.cover_asset_rel ? (
                        <img
                          src={assetUrl(profile, cm.cover_asset_rel)}
                          alt={cm.name}
                          className="detail-cast-avatar"
                        />
                      ) : (
                        <UserCheck size={14} />
                      )}
                      <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        <strong>{cm.name}</strong>
                      </span>
                      {cm.is_primary && <span className="badge badge-green">Primary</span>}
                    </button>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
                      <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        {cm.observation_count}×{typeof cm.confidence === 'number' ? ` · ${Math.round(cm.confidence * 100)}%` : ''}
                      </span>
                      {!cm.is_primary && (
                        <button
                          type="button"
                          style={{ padding: '2px 7px', fontSize: 11 }}
                          onClick={() => void handleMoveActress(String(cm.actress_id))}
                          disabled={moveBusy}
                        >
                          Make primary
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Technical Info */}
          <div className="panel">
            <h3 style={{ marginBottom: 10 }}>Technical Details</h3>
            <div className="spec-grid">
              <div className="spec-cell">
                <div className="spec-cell-label">Resolution</div>
                <strong>{video.width && video.height ? `${video.width}×${video.height}` : '—'}</strong> ({video.res_bucket.toUpperCase()})
              </div>
              <div className="spec-cell">
                <div className="spec-cell-label">Duration · Format</div>
                <strong>{formatDuration(video.duration)}</strong> · <strong>{video.ext.toUpperCase()}</strong>
              </div>
              <div className="spec-cell">
                <div className="spec-cell-label">Frame Rate · Bitrate</div>
                <strong>{video.fps ? `${video.fps} fps` : '—'}</strong> · <strong>{video.bitrate ? `${(video.bitrate / 1_000_000).toFixed(2)} Mbps` : '—'}</strong>
              </div>
              <div className="spec-cell">
                <div className="spec-cell-label">Codecs · Size</div>
                <strong>{video.video_codec || '—'} / {video.audio_codec || '—'}</strong> · <strong>{formatBytes(video.size_bytes)}</strong>
              </div>
            </div>
          </div>
        </div>
      </div>
      <AnimatePresence>
        {playerOpen && (
          <VideoPlayerModal
            key="detail-player"
            video={video}
            onClose={() => {
              setPlayerOpen(false);
              void load();
              notifyMutated();
            }}
          />
        )}
      </AnimatePresence>
    </div>
  );
};
