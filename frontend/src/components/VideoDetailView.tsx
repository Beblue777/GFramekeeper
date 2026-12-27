import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft, Check, Download, Eye, EyeOff, FolderOpen, Grid, Image, Pencil, Play,
  Plus, RefreshCw, RotateCcw, Sparkles, Trash2, Unlock, UserCheck, X,
} from 'lucide-react';
import {
  apiRequest, assetUrl, downloadAuthenticatedAsset, formatBytes, formatDuration, openLocalVideoNative,
  openSheetViewerNative, sheetImageUrl, showInExplorerNative, stillImageUrl,
} from '../api/client';
import { RATING_OPTIONS, type ActressItem, type ProfileId, type RatingValue, type VideoDetail } from '../types';
import type { DeleteTarget } from './Modals';

interface VideoDetailProps {
  videoId: number;
  profile: ProfileId;
  epoch: number;
  refreshToken?: number;
  onBack: () => void;
  onOpenActress: (actressId: number) => void;
  onOpenSheetInline: (videoId: number, title: string) => void;
  onRequestDelete: (target: DeleteTarget) => void;
  onMutated: () => void;
}

export const VideoDetailView: React.FC<VideoDetailProps> = ({
  videoId, profile, epoch, refreshToken, onBack, onOpenActress, onOpenSheetInline, onRequestDelete, onMutated,
}) => {
  const [video, setVideo] = useState<VideoDetail | null>(null);
  const [actresses, setActresses] = useState<ActressItem[]>([]);
  const [actressQuery, setActressQuery] = useState('');
  const [newTag, setNewTag] = useState('');
  const [frameTs, setFrameTs] = useState('');
  const [busyMsg, setBusyMsg] = useState('');
  const [notice, setNotice] = useState('');
  const [stillModalOpen, setStillModalOpen] = useState(false);
  const [editingTitle, setEditingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState('');
  const loadSeqRef = useRef(0);
  const actressSeqRef = useRef(0);
  const suppressNextRefreshRef = useRef(false);

  const notifyMutated = () => {
    suppressNextRefreshRef.current = true;
    onMutated();
  };

  const load = async () => {
    const seq = ++loadSeqRef.current;
    const res = await apiRequest<{ video: VideoDetail }>(`/api/videos/${videoId}`);
    if (seq !== loadSeqRef.current) return;
    setVideo(res.video);
  };

  useEffect(() => {
    // Reset transient UI state cleanly whenever navigating to a different video or profile
    setVideo(null);
    setEditingTitle(false);
    setTitleDraft('');
    setStillModalOpen(false);
    setNotice('');
    setBusyMsg('');
    setNewTag('');
    setFrameTs('');
    setActressQuery('');
    load().catch((e) => setNotice(e?.message || 'Failed to load video'));
  }, [videoId, profile, epoch]);

  const initialRefreshRef = useRef(refreshToken);
  useEffect(() => {
    if (refreshToken === undefined || refreshToken === initialRefreshRef.current) return;
    initialRefreshRef.current = refreshToken;
    if (suppressNextRefreshRef.current) {
      suppressNextRefreshRef.current = false;
      return;
    }
    load().catch(() => {});
  }, [refreshToken]);

  // Live searchable actress options (no 200-actress cap)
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
        })
        .catch(() => {
          // Non-fatal: keep existing options
        });
    }, actressQuery.trim() ? 180 : 0);
    return () => window.clearTimeout(timer);
  }, [actressQuery, profile, epoch, videoId]);

  // Intercept Escape in capture phase while the cover/still lightbox is open so App.tsx doesn't navigate Back
  useEffect(() => {
    if (!stillModalOpen) return;
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        setStillModalOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyCapture, true);
    return () => window.removeEventListener('keydown', onKeyCapture, true);
  }, [stillModalOpen]);

  // Always include current primary actress and cast matches so actresses ranked >100 never display as "Uncredited"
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
        <button onClick={onBack}><ArrowLeft size={14} /> Back</button>
        <p style={{ color: 'var(--text-muted)', marginTop: 16 }}>{notice || 'Loading video details…'}</p>
      </div>
    );
  }

  const updateMeta = async (patch: Record<string, any>) => {
    try {
      const res = await apiRequest<{ video: VideoDetail }>(`/api/videos/${video.id}`, {
        method: 'PATCH',
        body: JSON.stringify(patch),
      });
      setVideo((prev) => (prev ? { ...prev, ...res.video } : null));
      notifyMutated();
      return true;
    } catch (err: any) {
      setNotice(err?.message || 'Failed to update video');
      return false;
    }
  };

  const handleAddTag = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTag.trim()) return;
    try {
      await apiRequest(`/api/videos/${video.id}/tags`, {
        method: 'POST',
        body: JSON.stringify({ tag: newTag.trim() }),
      });
      setNewTag('');
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || 'Failed to add keyword');
    }
  };

  const handleRemoveTag = async (tag: string) => {
    try {
      await apiRequest(`/api/videos/${video.id}/tags?tag=${encodeURIComponent(tag)}`, { method: 'DELETE' });
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || `Failed to remove keyword "${tag}"`);
    }
  };

  const handleRestoreTag = async (tag: string) => {
    try {
      await apiRequest(`/api/videos/${video.id}/tags/restore?tag=${encodeURIComponent(tag)}`, { method: 'POST' });
      setNotice(`Restored tag "${tag}".`);
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || `Failed to restore keyword "${tag}"`);
    }
  };

  const handleUnlockThumb = async () => {
    try {
      await apiRequest(`/api/videos/${video.id}/thumbnails/select`, {
        method: 'POST',
        body: JSON.stringify({ unlock: true }),
      });
      setNotice('Automatic thumbnail selection unlocked.');
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || 'Failed to unlock automatic thumbnail');
    }
  };

  const handleSaveTitle = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!titleDraft.trim()) return;
    const ok = await updateMeta({ title: titleDraft.trim() });
    if (ok) {
      setEditingTitle(false);
      setNotice('Title updated.');
    }
  };

  const handleReanalyzeTags = async () => {
    setBusyMsg('Re-analyzing tags with active model…');
    setNotice('');
    try {
      const res = await apiRequest<{ models_used: string[]; applied_tags: string[] }>(
        `/api/videos/${video.id}/reanalyze-tags`,
        { method: 'POST' },
      );
      setNotice(`Re-analyzed using ${res.models_used.join(' → ')} (${res.applied_tags.length} tags applied).`);
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || 'Re-analyze tags failed');
    } finally {
      setBusyMsg('');
    }
  };

  const handleFindBetterThumbs = async () => {
    setBusyMsg('Sampling unexplored timeline positions…');
    setNotice('');
    try {
      const res = await apiRequest<{ added_candidates: number; exhausted: boolean; message?: string }>(
        `/api/videos/${video.id}/thumbnails/find-better`,
        { method: 'POST' },
      );
      setNotice(
        res.exhausted
          ? res.message || `Added ${res.added_candidates} candidates — timeline search is now exhausted.`
          : `Sampled ${res.added_candidates} new face thumbnail candidates.`,
      );
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || 'Thumbnail search failed');
    } finally {
      setBusyMsg('');
    }
  };

  const handleSelectCandidate = async (candidateId: number) => {
    try {
      await apiRequest(`/api/videos/${video.id}/thumbnails/select`, {
        method: 'POST',
        body: JSON.stringify({ candidate_id: candidateId }),
      });
      setNotice('Manual thumbnail saved and locked.');
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || 'Failed to select thumbnail candidate');
    }
  };

  const handleGenerateStill = async (useCustomFrame: boolean) => {
    let ts: number | undefined;
    if (useCustomFrame) {
      if (frameTs.trim() === '') {
        setNotice('Enter a timestamp in seconds before clicking Use frame.');
        return;
      }
      const parsed = Number(frameTs);
      if (!Number.isFinite(parsed) || parsed < 0) {
        setNotice('Frame timestamp must be 0 or greater.');
        return;
      }
      if (video.duration && parsed > video.duration) {
        setNotice(`Frame timestamp (${parsed}s) exceeds video duration (${formatDuration(video.duration)}).`);
        return;
      }
      ts = parsed;
    }
    setBusyMsg('Generating accompanying screenshot…');
    setNotice('');
    try {
      await apiRequest(`/api/videos/${video.id}/still/generate`, {
        method: 'POST',
        body: JSON.stringify({ timestamp_sec: ts }),
      });
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || 'Could not generate still');
    } finally {
      setBusyMsg('');
    }
  };

  const handleGenerateAICover = async () => {
    setBusyMsg('Analyzing video content with AI to choose the best cover…');
    setNotice('');
    try {
      const res = await apiRequest<{
        timestamp_sec: number;
        score: number;
        model_used: string;
        reason: string;
      }>(`/api/videos/${video.id}/cover/generate-ai`, { method: 'POST' });
      setNotice(`AI cover generated using ${res.model_used} @ ${formatDuration(res.timestamp_sec)} (score ${res.score}). ${res.reason}`);
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || 'Could not generate AI cover');
    } finally {
      setBusyMsg('');
    }
  };

  const handleResyncSidecars = async () => {
    setBusyMsg('Scanning video folder for covers and screenshot sheets…');
    setNotice('');
    try {
      const res = await apiRequest<{ added: number; updated: number; total: number }>(
        `/api/videos/${video.id}/sidecars/resync`,
        { method: 'POST' },
      );
      setNotice(`Folder media rescanned: ${res.total} image(s) matched (${res.added} new, ${res.updated} updated).`);
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || 'Could not rescan video folder');
    } finally {
      setBusyMsg('');
    }
  };

  const handleGenerateSheet = async () => {
    setBusyMsg('Generating timestamped screenshot sheet…');
    try {
      await apiRequest(`/api/videos/${video.id}/sheet/generate`, { method: 'POST' });
      setNotice('Screenshot sheet generated.');
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || 'Could not generate sheet');
    } finally {
      setBusyMsg('');
    }
  };

  const handleOpenSheet = async () => {
    try {
      const openedNative = await openSheetViewerNative(video.id, video.title, profile, epoch);
      if (!openedNative) {
        onOpenSheetInline(video.id, video.title);
      }
    } catch {
      onOpenSheetInline(video.id, video.title);
    }
  };

  const handleMoveActress = async (targetId: string) => {
    const parsed = targetId === '' ? null : Number(targetId);
    try {
      await apiRequest(`/api/videos/${video.id}/move-actress`, {
        method: 'POST',
        body: JSON.stringify({ target_actress_id: parsed, separate_from_current: true }),
      });
      await load();
      notifyMutated();
    } catch (err: any) {
      setNotice(err?.message || 'Failed to update primary actress');
    }
  };

  const handlePlayLocal = async () => {
    try {
      await openLocalVideoNative(video.path);
    } catch (err: any) {
      setNotice(err?.message || 'Could not open video in local player');
    }
  };

  const handleShowInExplorer = async () => {
    try {
      await showInExplorerNative(video.path);
    } catch (err: any) {
      setNotice(err?.message || 'Could not reveal file in Windows Explorer');
    }
  };

  return (
    <div className="content-scroll">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14, flexWrap: 'wrap', gap: 10 }}>
        <button onClick={onBack} data-testid="detail-back-btn"><ArrowLeft size={14} /> Back</button>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button className="btn-primary" onClick={handlePlayLocal}>
            <Play size={14} /> Play on PC
          </button>
          <button onClick={handleShowInExplorer}>
            <FolderOpen size={14} /> Show in Windows Explorer
          </button>
          <button
            className="btn-danger"
            onClick={() => onRequestDelete({ kind: 'video', videoId: video.id, title: video.title, pcPath: video.path })}
          >
            <Trash2 size={14} /> Delete video
          </button>
        </div>
      </div>

      {notice && <div className="panel panel-notice">{notice}</div>}
      {busyMsg && <div className="panel panel-warn">{busyMsg}</div>}

      <div className="detail-layout">
        {/* Left: Uncropped Main Hero Thumbnail + Side-by-Side Accompanying Still & Screenshot Sheet */}
        <div>
          {editingTitle ? (
            <form onSubmit={handleSaveTitle} style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 6 }}>
              <input
                type="text"
                value={titleDraft}
                onChange={(e) => setTitleDraft(e.target.value)}
                autoFocus
                style={{ flex: 1, fontSize: 18 }}
              />
              <button type="submit" className="btn-primary"><Check size={14} /> Save</button>
              <button type="button" onClick={() => setEditingTitle(false)}><X size={14} /></button>
            </form>
          ) : (
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
              <h1>{video.title}</h1>
              <button
                className="btn-quiet"
                title="Rename display title"
                onClick={() => { setTitleDraft(video.title); setEditingTitle(true); }}
              >
                <Pencil size={14} />
              </button>
            </div>
          )}
          <div style={{ fontSize: 12.5, color: 'var(--text-muted)', wordBreak: 'break-all', marginBottom: 14 }}>
            Original file: <strong>{video.filename}</strong><br />
            Path: {video.path}
          </div>

          {/* Primary Face-Oriented Thumbnail Hero Stage (100% uncropped object-fit: contain) */}
          <div className="panel" style={{ padding: 12, marginBottom: 14 }}>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 8, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span>Main Video Thumbnail {video.thumbnail_locked ? '· Manual Lock' : '· Auto Selected'}</span>
              <span>{formatDuration(video.duration)} · {video.width && video.height ? `${video.width}×${video.height}` : video.res_bucket.toUpperCase()}</span>
            </div>
            <div className="detail-hero-stage" data-testid="detail-hero-stage">
              {video.thumbnail_rel ? (
                <img
                  src={assetUrl(profile, video.thumbnail_rel, video.updated_at)}
                  alt={video.title}
                />
              ) : (
                <div className="media-placeholder" style={{ height: 220 }}>No thumbnail</div>
              )}
            </div>
          </div>

          {/* Secondary Visuals: Strictly Separated Screenshot Sheet & Cover Slots */}
          {(() => {
            const norm = (p: string | null | undefined) => (p || '').replace(/\\/g, '/').toLowerCase();
            const videoDir = norm(video.path).slice(0, Math.max(0, norm(video.path).lastIndexOf('/')));
            const isSheetInVideoFolder = Boolean(video.sheet_path && videoDir && norm(video.sheet_path).startsWith(`${videoDir}/`));
            const sheetBasename = video.sheet_path ? video.sheet_path.replace(/\\/g, '/').split('/').pop() : '';
            const coverBasename = video.still_path ? video.still_path.replace(/\\/g, '/').split('/').pop() : '';
            const coverSourceLabel = video.still_kind === 'cover'
              ? 'Folder Cover'
              : video.still_kind === 'ai_cover'
                ? 'AI Cover'
                : video.still_kind === 'sidecar'
                  ? 'Folder Still'
                  : video.still_kind === 'generated' || video.still_kind === 'frame'
                    ? 'Frame Still'
                    : 'Not set';

            return (
              <div className="detail-secondary-media-grid">
                <div className="panel" style={{ padding: 12, marginBottom: 0, display: 'flex', flexDirection: 'column', gap: 8 }}>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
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
                  <div
                    className="detail-secondary-frame"
                    onClick={() => video.has_sheet && handleOpenSheet()}
                    style={{ cursor: video.has_sheet ? 'pointer' : 'default' }}
                    data-testid="detail-sheet-card"
                  >
                    {video.has_sheet ? (
                      <img
                        src={video.sheet_preview_rel ? assetUrl(profile, video.sheet_preview_rel, video.updated_at) : sheetImageUrl(video.id, true, false, video.updated_at)}
                        alt="Screenshot sheet preview"
                        className="sheet-contain-top"
                      />
                    ) : (
                      <div className="media-placeholder">No screenshot sheet yet</div>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    <button onClick={handleGenerateSheet} disabled={Boolean(busyMsg)}>
                      <Grid size={13} /> {video.has_sheet ? 'Regenerate sheet' : 'Generate sheet'}
                    </button>
                    <button onClick={handleResyncSidecars} disabled={Boolean(busyMsg)} title="Scan the video folder for existing cover and screenshot sheet files">
                      <RefreshCw size={13} /> Scan folder media
                    </button>
                    {video.has_sheet && (
                      <>
                        <button className="btn-primary" onClick={handleOpenSheet} data-testid="detail-open-sheet-btn">
                          Viewer (Fit / 100%)
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            downloadAuthenticatedAsset(
                              sheetImageUrl(video.id, false, true),
                              `${video.title || `video_${video.id}`}_sheet.jpg`,
                            ).catch((err) => setNotice(err?.message || 'Export failed'))
                          }
                        >
                          <Download size={13} /> Export
                        </button>
                      </>
                    )}
                  </div>
                </div>

                <div className="panel" style={{ padding: 12, marginBottom: 0, display: 'flex', flexDirection: 'column', gap: 8 }}>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      <strong>Cover</strong>
                      {video.has_still && (
                        <span className="badge badge-green" style={{ fontSize: 10.5 }}>
                          {coverSourceLabel}
                        </span>
                      )}
                    </span>
                    <span>{video.has_still ? coverSourceLabel : 'None in folder'}</span>
                  </div>
                  {video.has_still && (video.still_kind === 'cover' || video.still_kind === 'sidecar') && coverBasename && (
                    <div style={{ fontSize: 11, color: 'var(--text-muted)', wordBreak: 'break-all' }}>{coverBasename}</div>
                  )}
                  <div
                    className="detail-secondary-frame"
                    onClick={() => video.has_still && setStillModalOpen(true)}
                    style={{ cursor: video.has_still ? 'pointer' : 'default' }}
                    data-testid={video.has_still ? 'detail-still-card' : 'detail-still-compact-bar'}
                  >
                    {video.has_still ? (
                      <img src={stillImageUrl(video.id, video.updated_at)} alt="Video cover" />
                    ) : (
                      <div className="media-placeholder">No cover in folder — generate one with AI</div>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                    <button
                      className="btn-primary"
                      onClick={handleGenerateAICover}
                      disabled={Boolean(busyMsg)}
                      data-testid="detail-ai-cover-btn"
                    >
                      <Sparkles size={13} /> {video.has_still ? 'Regenerate AI Cover' : 'Generate AI Cover'}
                    </button>
                    <button onClick={() => handleGenerateStill(false)} disabled={Boolean(busyMsg)}>
                      <Image size={13} /> Still
                    </button>
                    <input
                      type="number"
                      min={0}
                      max={video.duration ? Math.floor(video.duration) : undefined}
                      step="any"
                      placeholder="sec"
                      value={frameTs}
                      onChange={(e) => setFrameTs(e.target.value)}
                      style={{ width: 78, padding: '4px 6px' }}
                    />
                    <button onClick={() => handleGenerateStill(true)} disabled={Boolean(busyMsg)}>Use frame</button>
                  </div>
                </div>
              </div>
            );
          })()}

          {/* Alternate Face Thumbnail Candidates */}
          <div className="panel">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
              <h3>Thumbnail Candidates ({video.thumbnail_candidates.length})</h3>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                {video.thumbnail_locked && (
                  <button onClick={handleUnlockThumb} title="Allow automatic thumbnail updates">
                    <Unlock size={13} /> Unlock auto
                  </button>
                )}
                <button
                  onClick={handleFindBetterThumbs}
                  disabled={video.thumbnail_search_exhausted || Boolean(busyMsg)}
                >
                  <Sparkles size={14} />
                  {video.thumbnail_search_exhausted ? 'Timeline search exhausted' : 'Find better face thumbnails'}
                </button>
              </div>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(128px, 1fr))', gap: 8 }}>
              {video.thumbnail_candidates.map((c) => (
                <button
                  key={c.id}
                  onClick={() => handleSelectCandidate(c.id)}
                  style={{
                    padding: 4,
                    flexDirection: 'column',
                    borderColor: c.is_selected ? 'var(--green-900)' : 'var(--border-subtle)',
                    borderWidth: c.is_selected ? 2 : 1,
                  }}
                >
                  <img
                    src={assetUrl(profile, c.asset_rel)}
                    alt={`Candidate at ${c.timestamp_sec}s`}
                    style={{ width: '100%', aspectRatio: '16 / 9', objectFit: 'cover', borderRadius: 4 }}
                  />
                  <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                    {formatDuration(c.timestamp_sec)} · {c.score.toFixed(2)} {c.is_selected ? '✓' : ''}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right: Watch Status, Rating, Keywords, Cast, Technical Specs */}
        <div>
          <div className="panel">
            <h3 style={{ marginBottom: 10 }}>Watch Status & Rating</h3>
            <div style={{ display: 'flex', gap: 8, marginBottom: 12 }}>
              <button
                className={video.watched ? 'btn-primary' : ''}
                onClick={() => updateMeta({ watched: !video.watched })}
              >
                {video.watched ? <Eye size={14} /> : <EyeOff size={14} />}
                {video.watched ? 'Watched' : 'Unwatched'}
              </button>
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              {RATING_OPTIONS.map((r) => (
                <button
                  key={r}
                  className={video.rating === r ? 'btn-primary' : ''}
                  onClick={() => updateMeta({ rating: video.rating === r ? null : r as RatingValue })}
                >
                  {video.rating === r && <Check size={13} />} {r}
                </button>
              ))}
              <button
                className={video.rating === null ? 'btn-primary' : ''}
                onClick={() => updateMeta({ rating: null })}
              >
                Unrated
              </button>
            </div>
          </div>

          {/* Keywords & Contextual Re-analyze Tags (Right beside keywords; standalone Tagging tab retired) */}
          <div className="panel">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <h3>Keywords</h3>
              <button onClick={handleReanalyzeTags} disabled={Boolean(busyMsg)} data-testid="reanalyze-tags-btn">
                <RefreshCw size={13} /> Re-analyze tags
              </button>
            </div>
            {video.analyzed_models_used.length > 0 && (
              <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 8 }}>
                Last analyzed with: {video.analyzed_models_used.join(' → ')}
              </div>
            )}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 12 }}>
              {video.tags.map((t) => (
                <span
                  key={t.tag}
                  className={`badge ${t.source === 'manual' ? 'badge-accent' : ''}`}
                  style={{ gap: 5, padding: '4px 8px' }}
                  title={`Source: ${t.source}${t.model_used ? ' (' + t.model_used + ')' : ''}`}
                >
                  {t.tag}
                  <span style={{ opacity: 0.65, fontSize: 10 }}>
                    {t.source === 'manual' ? 'user' : t.source === 'metadata' ? 'meta' : 'ai'}
                  </span>
                  <button
                    className="btn-quiet"
                    style={{ padding: 0, marginLeft: 2 }}
                    onClick={() => handleRemoveTag(t.tag)}
                    title={t.source === 'manual' ? 'Remove tag' : 'Reject detected tag (preserved on re-analysis)'}
                  >
                    <X size={11} />
                  </button>
                </span>
              ))}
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
              <button type="submit"><Plus size={14} /> Add</button>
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
                      onClick={() => handleRestoreTag(rt)}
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
            <h3 style={{ marginBottom: 10 }}>Primary Actress & Local Cast</h3>
            <div style={{ marginBottom: 10 }}>
              <label style={{ fontSize: 12, color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>
                Primary Actress (at most one per video in browsing)
              </label>
              <input
                type="search"
                placeholder="Filter actresses by name or alias…"
                value={actressQuery}
                onChange={(e) => setActressQuery(e.target.value)}
                style={{ width: '100%', marginBottom: 6 }}
                aria-label="Filter actresses"
              />
              <select
                value={video.primary_actress_id ?? ''}
                onChange={(e) => handleMoveActress(e.target.value)}
                style={{ width: '100%' }}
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
                  <div
                    key={cm.actress_id}
                    style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '6px 8px', background: 'var(--bg-surface-muted)', borderRadius: 6 }}
                  >
                    <button className="btn-quiet" style={{ padding: 2 }} onClick={() => onOpenActress(cm.actress_id)}>
                      <UserCheck size={14} /> <strong>{cm.name}</strong>
                      {cm.is_primary && <span className="badge badge-green">Primary</span>}
                    </button>
                    <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                      {cm.observation_count} detections
                    </span>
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

      {stillModalOpen && (
        <div className="modal-backdrop" onClick={() => setStillModalOpen(false)} data-testid="detail-still-lightbox">
          <div
            style={{ maxWidth: '94vw', maxHeight: '94vh', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 10 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', width: '100%', gap: 12, color: '#f5f5f7', padding: '6px 12px', borderRadius: 999, background: 'rgba(28, 28, 30, 0.82)', backdropFilter: 'blur(16px)' }}>
              <span style={{ fontSize: 13, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {video.still_path ? video.still_path.replace(/\\/g, '/').split('/').pop() : 'Accompanying screenshot'}
              </span>
              <button type="button" onClick={() => setStillModalOpen(false)} data-testid="detail-still-lightbox-close">
                <X size={14} /> Close (Esc)
              </button>
            </div>
            <img
              src={stillImageUrl(video.id, video.updated_at)}
              alt="Original accompanying screenshot"
              style={{ maxWidth: '90vw', maxHeight: '84vh', borderRadius: 8 }}
            />
          </div>
        </div>
      )}
    </div>
  );
};
