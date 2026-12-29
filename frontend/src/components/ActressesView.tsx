import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowLeft, Check, Film, Globe, Grid, Grid2x2, Grid3x3, Heart, Image, LayoutGrid, List, Maximize2, Merge, Pencil, Plus, ScanFace, Scissors, Sparkles, Upload, Users, X,
} from 'lucide-react';
import { apiRequest, assetUrl, formatDuration, openSheetViewerNative, sheetImageUrl, stillImageUrl } from '../api/client';
import { fetchCachedPage, getCachedPage, invalidateProfileCache, type CataloguePage, type FetchCachedResult } from '../api/cache';
import { CatalogueStatus, type PageState } from './CatalogueStatus';
import { WatchProgressBar } from './WatchProgressBar';
import {
  PAGE_SIZE_OPTIONS,
  type ActressItem,
  type AnchorFace,
  type MergeProvenance,
  type PageSize,
  type PortraitCandidate,
  type ProfileId,
  type SourceFolder,
  type SplitClusterPreview,
  type SuggestedMerge,
  type VideoItem,
} from '../types';

interface ActressesViewProps {
  profile: ProfileId;
  epoch: number;
  sources: SourceFolder[];
  refreshToken: number;
  page: number;
  pageSize: PageSize;
  favoritesOnly: boolean;
  searchQuery: string;
  onPageChange: (p: number) => void;
  onPageSizeChange: (ps: PageSize) => void;
  onFavoritesOnlyChange: (v: boolean) => void;
  onSearchQueryChange: (q: string) => void;
  selectedActressId: number | null;
  onSelectActress: (id: number | null) => void;
  onOpenVideo: (videoId: number) => void;
}

export const ActressesView: React.FC<ActressesViewProps> = ({
  profile, epoch, sources, refreshToken,
  page, pageSize, favoritesOnly, searchQuery,
  onPageChange, onPageSizeChange, onFavoritesOnlyChange, onSearchQueryChange,
  selectedActressId, onSelectActress, onOpenVideo,
}) => {
  const [items, setItems] = useState<ActressItem[]>([]);
  const [total, setTotal] = useState(0);
  const [totalPages, setTotalPages] = useState(1);
  const [renamingId, setRenamingId] = useState<number | null>(null);
  const [renameDraft, setRenameDraft] = useState('');
  const [mergeSelected, setMergeSelected] = useState<number[]>([]);
  const [scanFolderId, setScanFolderId] = useState<string>('');
  const [notice, setNotice] = useState('');

  // Online lookup state
  const [lookupStatus, setLookupStatus] = useState<{ enabled: boolean; has_api_key: boolean } | null>(null);
  const [lookupKeyInput, setLookupKeyInput] = useState('');
  const [lookupConfirm, setLookupConfirm] = useState<any | null>(null);
  const [lookupResult, setLookupResult] = useState<any | null>(null);
  const [lookupBusy, setLookupBusy] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState('');
  const detailSeqRef = useRef(0);
  const detailAbortRef = useRef<AbortController | null>(null);

  // Drill-down detail state
  const [detail, setDetail] = useState<{ actress: ActressItem & { notes?: string }; videos: VideoItem[]; portrait_candidates: PortraitCandidate[]; anchor_faces?: AnchorFace[]; merge_provenance?: MergeProvenance[]; prototypes?: Array<{ proto_index: number; crop_asset_rel?: string | null }> } | null>(null);
  const [splitOpen, setSplitOpen] = useState(false);
  const [splitPreview, setSplitPreview] = useState<{ can_split: boolean; clusters: SplitClusterPreview[]; reason?: string | null } | null>(null);
  const [splitBusy, setSplitBusy] = useState(false);
  const [suggested, setSuggested] = useState<SuggestedMerge[]>([]);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [reviewIndex, setReviewIndex] = useState(0);
  const [aliasDraft, setAliasDraft] = useState('');
  const [actressViewMode, setActressViewMode] = useState<'small' | 'medium' | 'large' | 'list'>(() => {
    try {
      const saved = typeof window !== 'undefined' ? window.localStorage.getItem('fk_actress_view_mode') : null;
      if (saved === 'small' || saved === 'medium' || saved === 'large' || saved === 'list') return saved;
      return 'medium';
    } catch {
      return 'medium';
    }
  });
  const setAndPersistActressViewMode = (mode: 'small' | 'medium' | 'large' | 'list') => {
    setActressViewMode(mode);
    try { window.localStorage.setItem('fk_actress_view_mode', mode); } catch { /* ignore */ }
  };

  // Sequence counter & debounce prevent stale/late responses from overwriting newer page/search state!
  const fetchSeqRef = useRef(0);
  const galleryAbortRef = useRef<AbortController | null>(null);
  const prefetchTimerRef = useRef<number | null>(null);
  const [debouncedSearch, setDebouncedSearch] = useState(searchQuery);
  const [galleryState, setGalleryState] = useState<PageState>('loading');
  const [galleryRefresh, setGalleryRefresh] = useState(0);
  const refreshGallery = () => setGalleryRefresh((value) => value + 1);
  const searchPending = debouncedSearch !== searchQuery;
  const showGallery = !searchPending && (galleryState === 'ready' || galleryState === 'stale');

  useEffect(() => {
    if (!searchQuery) {
      setDebouncedSearch('');
      return;
    }
    const timer = window.setTimeout(() => setDebouncedSearch(searchQuery), 180);
    return () => window.clearTimeout(timer);
  }, [searchQuery]);

  // Capture-phase Escape handler for online lookup modals (blocks parent navigation Back)
  useEffect(() => {
    if (!lookupConfirm && !lookupResult) return;
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        if (!lookupBusy) {
          setLookupConfirm(null);
          setLookupResult(null);
        }
      }
    };
    window.addEventListener('keydown', onKeyCapture, true);
    return () => window.removeEventListener('keydown', onKeyCapture, true);
  }, [lookupConfirm, lookupResult, lookupBusy]);

  const buildGalleryPath = (targetPage: number) => {
    const params = new URLSearchParams({
      page: String(targetPage),
      page_size: String(pageSize),
      favorites_only: favoritesOnly ? 'true' : 'false',
    });
    if (debouncedSearch.trim()) params.set('q', debouncedSearch.trim());
    return `/api/actresses?${params.toString()}`;
  };

  const loadGallery = async () => {
    galleryAbortRef.current?.abort();
    const ac = new AbortController();
    galleryAbortRef.current = ac;
    const seq = ++fetchSeqRef.current;
    const reqPath = buildGalleryPath(page);
    const cached = getCachedPage<CataloguePage<ActressItem>>(profile, epoch, reqPath);
    setGalleryState(cached ? 'ready' : 'loading');
    if (cached) {
      setItems(cached.data.items || []);
      setTotal(cached.data.total || 0);
      setTotalPages(cached.data.total_pages || 1);
    }

    let res: FetchCachedResult<CataloguePage<ActressItem>>;
    try {
      res = await fetchCachedPage(profile, epoch, reqPath, { signal: ac.signal });
    } catch {
      if (ac.signal.aborted || seq !== fetchSeqRef.current) return;
      setGalleryState(cached ? 'stale' : 'error');
      return;
    }
    if (seq !== fetchSeqRef.current) return;
    const maxPages = Math.max(1, res.data.total_pages || 1);
    if (page > maxPages) {
      onPageChange(maxPages);
      return;
    }
    setGalleryState('ready');
    if (!res.notModified) {
      setItems(res.data.items || []);
      setTotal(res.data.total || 0);
      setTotalPages(maxPages);
    }

    // Quietly prefetch next page into LRU cache so paging feels instantaneous
    if (prefetchTimerRef.current) {
      window.clearTimeout(prefetchTimerRef.current);
      prefetchTimerRef.current = null;
    }
    if (page < maxPages && !debouncedSearch.trim()) {
      const nextPath = buildGalleryPath(page + 1);
      prefetchTimerRef.current = window.setTimeout(() => {
        fetchCachedPage(profile, epoch, nextPath, { signal: ac.signal }).catch(() => {});
      }, 180);
    }
  };

  const loadDetail = async (id: number) => {
    detailAbortRef.current?.abort();
    const ac = new AbortController();
    detailAbortRef.current = ac;
    const seq = ++detailSeqRef.current;
    setDetailError('');
    setDetailLoading(true);
    try {
      const res = await apiRequest<any>(`/api/actresses/${id}`, { signal: ac.signal });
      if (seq !== detailSeqRef.current) return;
      setDetail(res);
    } catch (err: any) {
      if (err?.name === 'AbortError' || seq !== detailSeqRef.current) return;
      setDetailError(err?.message || 'Could not load actress details.');
    } finally {
      if (seq === detailSeqRef.current) setDetailLoading(false);
    }
  };

  useEffect(() => {
    apiRequest<{ enabled: boolean; has_api_key: boolean }>('/api/actresses/online-lookup/status')
      .then(setLookupStatus)
      .catch(() => {});
  }, [profile, epoch]);

  useEffect(() => {
    let cancelled = false;
    apiRequest<{ items: SuggestedMerge[] }>('/api/actresses/suggested-merges')
      .then((res) => {
        if (!cancelled) setSuggested(res.items || []);
      })
      .catch(() => {
        if (!cancelled) setSuggested([]);
      });
    return () => { cancelled = true; };
  }, [profile, epoch, refreshToken, galleryRefresh]);

  useEffect(() => {
    setDetail((prev) => (prev && prev.actress?.id === selectedActressId ? prev : null));
    setDetailError('');
  }, [selectedActressId, profile, epoch]);

  // Notice: refreshToken (from SSE/job progress) reloads CURRENT page without ever resetting `page` to 1!
  useEffect(() => {
    if (selectedActressId !== null) {
      loadDetail(selectedActressId).catch(() => {});
      return () => detailAbortRef.current?.abort();
    }
    if (searchPending) {
      setGalleryState('loading');
      return;
    }
    loadGallery();
    return () => {
      galleryAbortRef.current?.abort();
      if (prefetchTimerRef.current) window.clearTimeout(prefetchTimerRef.current);
    };
  }, [profile, epoch, page, pageSize, favoritesOnly, debouncedSearch, searchPending, refreshToken, galleryRefresh, selectedActressId]);

  const handleToggleFav = async (act: ActressItem) => {
    try {
      await apiRequest(`/api/actresses/${act.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ is_favorite: !act.is_favorite }),
      });
      invalidateProfileCache(profile);
      if (selectedActressId === act.id) await loadDetail(act.id);
      else refreshGallery();
    } catch (err: any) {
      setNotice(err?.message || 'Could not update favorite status');
    }
  };

  const handleRenameSubmit = async (id: number) => {
    try {
      await apiRequest(`/api/actresses/${id}`, {
        method: 'PATCH',
        body: JSON.stringify({ name: renameDraft }),
      });
      invalidateProfileCache(profile);
      setRenamingId(null);
      if (selectedActressId === id) await loadDetail(id);
      else refreshGallery();
    } catch (err: any) {
      setNotice(err?.message || 'Could not rename actress');
    }
  };

  const handleToggleMergeSelect = (id: number) => {
    setMergeSelected((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 2) return [prev[1], id];
      return [...prev, id];
    });
  };

  const handleMergeSelected = async () => {
    if (mergeSelected.length !== 2) return;
    const [winnerId, absorbedId] = mergeSelected;
    try {
      await apiRequest('/api/actresses/merge', {
        method: 'POST',
        body: JSON.stringify({ winner_id: winnerId, absorbed_id: absorbedId }),
      });
      invalidateProfileCache(profile);
      setMergeSelected([]);
      setNotice('Merged selected actress groups.');
      refreshGallery();
    } catch (err: any) {
      setNotice(err?.message || 'Could not merge selected actresses');
    }
  };

  const triggerFaceJob = async (endpoint: string, body: Record<string, any> = {}) => {
    setNotice('');
    try {
      await apiRequest(endpoint, { method: 'POST', body: JSON.stringify(body) });
      setNotice('Face job started — monitor progress in Job Status.');
    } catch (err: any) {
      setNotice(err?.message || 'Could not start face job');
    }
  };

  const handleRequestOnlineLookup = async (actressId: number) => {
    setLookupResult(null);
    setNotice('');
    try {
      const conf = await apiRequest('/api/actresses/online-lookup/confirm', {
        method: 'POST',
        body: JSON.stringify({ actress_ids: [actressId] }),
      });
      setLookupConfirm({ ...conf, actress_id: actressId });
    } catch (err: any) {
      setNotice(err?.message || 'Could not prepare online performer lookup');
    }
  };

  const handleConfirmOnlineLookup = async (autoName: boolean) => {
    if (!lookupConfirm || lookupBusy) return;
    setLookupBusy(true);
    try {
      const res = await apiRequest('/api/actresses/online-lookup/run', {
        method: 'POST',
        body: JSON.stringify({
          actress_id: lookupConfirm.actress_id,
          confirmed: true,
          auto_name_if_corroborated: autoName,
        }),
      });
      invalidateProfileCache(profile);
      setLookupResult(res);
      setLookupConfirm(null);
      if (selectedActressId === lookupConfirm.actress_id) await loadDetail(lookupConfirm.actress_id);
      else refreshGallery();
    } catch (err: any) {
      setNotice(err?.message || 'Online lookup failed');
      setLookupConfirm(null);
    } finally {
      setLookupBusy(false);
    }
  };

  const lookupModals = (
    <>
      {lookupConfirm && (
        <div className="modal-backdrop" onClick={() => !lookupBusy && setLookupConfirm(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <h2 style={{ margin: 0 }}>Confirm online performer lookup</h2>
              <button className="btn-quiet" disabled={lookupBusy} onClick={() => setLookupConfirm(null)} aria-label="Close">
                <X size={15} />
              </button>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginTop: 0 }}>{lookupConfirm.data_sent}</p>
            <div className="panel" style={{ fontSize: 12.5 }}>
              <div><strong>Destination:</strong> {lookupConfirm.destination}</div>
              <div><strong>Scope:</strong> {lookupConfirm.scope} ({lookupConfirm.count} portrait crop)</div>
              {lookupConfirm.crops?.map((c: any) => (
                <div key={c.actress_id} style={{ display: 'flex', alignItems: 'center', gap: 10, marginTop: 8 }}>
                  {c.crop_asset_rel && (
                    <img src={assetUrl(profile, c.crop_asset_rel)} alt={c.current_name} style={{ width: 56, height: 56, borderRadius: 6, objectFit: 'cover' }} />
                  )}
                  <span>{c.current_name} ({c.crop_asset_rel || 'no crop'})</span>
                </div>
              ))}
            </div>
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
              <button disabled={lookupBusy} onClick={() => setLookupConfirm(null)}>Cancel</button>
              <button disabled={lookupBusy} onClick={() => handleConfirmOnlineLookup(false)}>
                {lookupBusy ? 'Searching…' : 'Search & review manually'}
              </button>
              <button className="btn-primary" disabled={lookupBusy} onClick={() => handleConfirmOnlineLookup(true)}>
                {lookupBusy ? 'Searching…' : 'Search & auto-name if corroborated'}
              </button>
            </div>
          </div>
        </div>
      )}

      {lookupResult && (
        <div className="modal-backdrop" onClick={() => !lookupBusy && setLookupResult(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <h2 style={{ margin: 0 }}>Online lookup candidates</h2>
              <button className="btn-quiet" disabled={lookupBusy} onClick={() => setLookupResult(null)} aria-label="Close">
                <X size={15} />
              </button>
            </div>
            {lookupResult.auto_applied && (
              <div className="badge badge-accent" style={{ marginBottom: 10 }}>
                Auto-named to {lookupResult.chosen_name} (corroborated across independent sources)
              </div>
            )}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginBottom: 14 }}>
              {(lookupResult.candidates || []).map((c: any) => (
                <div key={c.name} className="panel" style={{ padding: 10, marginBottom: 0 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <strong>{c.name}</strong>
                    <button
                      disabled={lookupBusy}
                      onClick={async () => {
                        setLookupBusy(true);
                        try {
                          await apiRequest(`/api/actresses/${lookupResult.actress_id}`, { method: 'PATCH', body: JSON.stringify({ name: c.name }) });
                          invalidateProfileCache(profile);
                          const targetId = lookupResult.actress_id;
                          setLookupResult(null);
                          if (selectedActressId === targetId) await loadDetail(targetId);
                          else refreshGallery();
                        } catch (err: any) {
                          setNotice(err?.message || 'Failed to apply performer name');
                        } finally {
                          setLookupBusy(false);
                        }
                      }}
                    >Apply name</button>
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                    Score: {c.vision_score} · {c.wikidata_corroborated ? 'Wikidata corroborated' : 'Web entity only'}
                  </div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 4 }}>
                    {(c.sources || []).map((s: any, idx: number) => (
                      <a key={idx} href={s.url} target="_blank" rel="noreferrer" style={{ fontSize: 11.5, color: 'var(--accent-primary)' }}>
                        {s.source}
                      </a>
                    ))}
                  </div>
                </div>
              ))}
              {(!lookupResult.candidates || lookupResult.candidates.length === 0) && <p>No performer candidates found.</p>}
            </div>
            <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
              <button disabled={lookupBusy} onClick={() => setLookupResult(null)}>Close</button>
            </div>
          </div>
        </div>
      )}
    </>
  );

  // ---- Actress Drill-Down View ----
  if (selectedActressId !== null && !detail) {
    return (
      <div className="content-scroll">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
          <button onClick={() => onSelectActress(null)} data-testid="actress-back-btn">
            <ArrowLeft size={14} /> Back to Actresses
          </button>
        </div>
        {detailError ? (
          <div className="panel panel-danger" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
            <span>{detailError}</span>
            <button onClick={() => loadDetail(selectedActressId)}>Retry</button>
          </div>
        ) : (
          <div className="panel" style={{ color: 'var(--text-muted)' }}>
            {detailLoading ? 'Loading actress details…' : 'Preparing actress details…'}
          </div>
        )}
      </div>
    );
  }

  if (selectedActressId !== null && detail) {
    const a = detail.actress;
    return (
      <div className="content-scroll">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
          <button onClick={() => onSelectActress(null)} data-testid="actress-back-btn">
            <ArrowLeft size={14} /> Back to Actresses
          </button>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              data-testid="refresh-actress-thumbnails"
              title="Regenerate face thumbnails for this actress. Locked thumbnails stay in place."
              onClick={() => {
                apiRequest('/api/thumbnails/refresh', {
                  method: 'POST',
                  body: JSON.stringify({ actress_id: a.id, blocking: false }),
                })
                  .then(() => setNotice(`Refreshing thumbnails for ${a.display_name}. Locked thumbnails stay in place. Job Status shows refreshed, locked, and failed.`))
                  .catch((err) => setNotice(err?.message || 'Could not refresh thumbnails'));
              }}
            >
              <Image size={14} /> Refresh thumbnails
            </button>
            <button onClick={() => handleToggleFav(a)}>
              <Heart size={14} fill={a.is_favorite ? 'var(--accent-rose)' : 'none'} color={a.is_favorite ? 'var(--accent-rose)' : undefined} />
              {a.is_favorite ? 'Favorited' : 'Favorite'}
            </button>
            {lookupStatus?.enabled && (
              <button onClick={() => handleRequestOnlineLookup(a.id)}>
                <Globe size={14} /> Online performer search
              </button>
            )}
          </div>
        </div>

        {notice && <div className="panel panel-notice">{notice}</div>}

        <div className="panel" style={{ display: 'grid', gridTemplateColumns: '160px 1fr', gap: 18 }}>
          <div className="glass-media-well" style={{ width: 160, height: 160, borderRadius: 16 }}>
            {a.cover_asset_rel ? (
              <img src={assetUrl(profile, a.cover_asset_rel, a.cover_asset_rel)} alt={a.display_name} decoding="async" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
            ) : (
              <div className="media-placeholder">No portrait</div>
            )}
          </div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 8 }}>
              {renamingId === a.id ? (
                <>
                  <input type="text" value={renameDraft} onChange={(e) => setRenameDraft(e.target.value)} autoFocus />
                  <button className="btn-primary" onClick={() => handleRenameSubmit(a.id)}><Check size={13} /> Save</button>
                  <button onClick={() => setRenamingId(null)}><X size={13} /></button>
                </>
              ) : (
                <>
                  <h1>{a.display_name}</h1>
                  <button onClick={() => { setRenamingId(a.id); setRenameDraft(a.name || ''); }}>
                    <Pencil size={13} /> Rename
                  </button>
                </>
              )}
            </div>
            <div style={{ color: 'var(--text-secondary)', marginBottom: 10 }}>
              {a.video_count} primary {a.video_count === 1 ? 'video' : 'videos'}
              {a.cover_locked ? ' · Manual portrait locked' : ''}
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 10 }}>
              <button
                data-testid="split-actress"
                onClick={async () => {
                  setSplitBusy(true);
                  try {
                    const preview = await apiRequest<{ can_split: boolean; clusters: SplitClusterPreview[]; reason?: string | null }>(
                      `/api/actresses/${a.id}/split-preview`,
                    );
                    setSplitPreview(preview);
                    setSplitOpen(true);
                    window.setTimeout(() => {
                      const panel = document.querySelector('[data-testid="split-actress-preview"]');
                      if (panel && typeof panel.scrollIntoView === 'function') {
                        panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
                      }
                    }, 0);
                  } catch (err: any) {
                    setNotice(err?.message || 'Could not preview actress split');
                  } finally {
                    setSplitBusy(false);
                  }
                }}
                disabled={splitBusy}
              >
                <Scissors size={13} /> Split actress
              </button>
            </div>
            {detail.merge_provenance && detail.merge_provenance.length > 0 && (
              <div data-testid="merge-provenance" style={{ marginBottom: 10, fontSize: 12, color: 'var(--text-secondary)' }}>
                Last grouping: {detail.merge_provenance[0].rule.replace(/_/g, ' ')}
                {' · '}score {detail.merge_provenance[0].score.toFixed(3)}
                {' · '}consensus {detail.merge_provenance[0].consensus_sim.toFixed(3)}
              </div>
            )}

            {/* Aliases */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center', marginBottom: 10 }}>
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>Aliases:</span>
              {a.aliases.map((al) => (
                <span key={al} className="badge">
                  {al}
                  <button
                    className="btn-quiet"
                    style={{ padding: 0, marginLeft: 4 }}
                    onClick={async () => {
                      try {
                        await apiRequest(`/api/actresses/${a.id}`, { method: 'PATCH', body: JSON.stringify({ remove_alias: al }) });
                        invalidateProfileCache(profile);
                        await loadDetail(a.id);
                      } catch (err: any) {
                        setNotice(err?.message || 'Could not remove alias');
                      }
                    }}
                  ><X size={10} /></button>
                </span>
              ))}
              <input
                type="text"
                placeholder="Add alias…"
                value={aliasDraft}
                onChange={(e) => setAliasDraft(e.target.value)}
                style={{ width: 140, padding: '4px 8px' }}
              />
              <button
                onClick={async () => {
                  if (!aliasDraft.trim()) return;
                  try {
                    await apiRequest(`/api/actresses/${a.id}`, { method: 'PATCH', body: JSON.stringify({ add_alias: aliasDraft.trim() }) });
                    invalidateProfileCache(profile);
                    setAliasDraft('');
                    await loadDetail(a.id);
                  } catch (err: any) {
                    setNotice(err?.message || 'Could not add alias');
                  }
                }}
              ><Plus size={12} /> Add</button>
            </div>

            {/* User-labeled Reference Face Upload */}
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
              <span className="badge badge-accent" style={{ padding: '5px 10px' }}>
                <Upload size={12} /> &nbsp;Upload reference face
              </span>
              <input
                type="file"
                accept="image/*"
                style={{ display: 'none' }}
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  e.target.value = '';
                  if (!file) return;
                  try {
                    const fd = new FormData();
                    fd.append('file', file);
                    await apiRequest(`/api/actresses/${a.id}/reference-face`, { method: 'POST', body: fd });
                    invalidateProfileCache(profile);
                    setNotice('Reference face uploaded and saved.');
                    await loadDetail(a.id);
                  } catch (err: any) {
                    setNotice(err?.message || 'Failed to upload reference face');
                  }
                }}
              />
            </label>
          </div>
        </div>

        {Array.isArray(detail.prototypes) && detail.prototypes.length > 0 && (
          <div className="panel" data-testid="actress-prototypes">
            <h3>Face profiles</h3>
            <div style={{ display: 'flex', gap: 8, overflowX: 'auto' }}>
              {detail.prototypes.map((p) => (
                <div key={p.proto_index} style={{ textAlign: 'center' }}>
                  {p.crop_asset_rel ? (
                    <img src={assetUrl(profile, p.crop_asset_rel)} alt={`Profile ${p.proto_index + 1}`} style={{ width: 64, height: 64, objectFit: 'cover', borderRadius: 6 }} />
                  ) : (
                    <div style={{ width: 64, height: 64, borderRadius: 6, background: 'var(--bg-muted)' }} />
                  )}
                  <div style={{ fontSize: 11 }}>Profile {p.proto_index + 1}</div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Portrait Chooser (Scan Crops + Verified Catalogue Thumbnail Faces) */}
        <div className="panel">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <h3>Portrait Chooser (Scan Crops & Verified Catalogue Thumbnails)</h3>
            {a.cover_locked && (
              <button onClick={async () => {
                try {
                  await apiRequest(`/api/actresses/${a.id}`, { method: 'PATCH', body: JSON.stringify({ reset_cover: true }) });
                  invalidateProfileCache(profile);
                  await loadDetail(a.id);
                } catch (err: any) {
                  setNotice(err?.message || 'Could not reset portrait');
                }
              }}>Reset to automatic portrait</button>
            )}
          </div>
          <div style={{ display: 'flex', gap: 8, overflowX: 'auto', paddingBottom: 6 }}>
            {detail.portrait_candidates.map((pc) => (
              <div key={pc.asset_rel} style={{ flex: '0 0 92px', display: 'flex', flexDirection: 'column', gap: 4 }}>
                <button
                  onClick={async () => {
                    try {
                      await apiRequest(`/api/actresses/${a.id}`, {
                        method: 'PATCH',
                        body: JSON.stringify({ cover_asset_rel: pc.asset_rel, cover_source: pc.source }),
                      });
                      invalidateProfileCache(profile);
                      await loadDetail(a.id);
                    } catch (err: any) {
                      setNotice(err?.message || 'Could not set portrait');
                    }
                  }}
                  style={{
                    padding: 4,
                    flexDirection: 'column',
                    borderColor: pc.pinned ? 'var(--accent-primary)' : (a.cover_asset_rel === pc.asset_rel ? 'var(--accent-primary)' : 'var(--border-subtle)'),
                    borderWidth: pc.pinned || a.cover_asset_rel === pc.asset_rel ? 2 : 1,
                  }}
                >
                  <img
                    src={assetUrl(profile, pc.asset_rel)}
                    alt={pc.source_kind}
                    decoding="async"
                    style={{ width: 82, height: 82, objectFit: 'cover', borderRadius: 4 }}
                  />
                  <span style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                    {pc.pinned ? 'Pinned anchor' : (pc.source === 'thumbnail' ? 'Thumbnail' : 'Scan crop')}
                  </span>
                </button>
                {pc.observation_id ? (
                  <button
                    data-testid={`pin-anchor-${pc.observation_id}`}
                    onClick={async () => {
                      try {
                        if (pc.pinned && pc.anchor_id) {
                          await apiRequest(`/api/actresses/${a.id}/anchors/${pc.anchor_id}`, { method: 'DELETE' });
                        } else {
                          await apiRequest(`/api/actresses/${a.id}/anchors`, {
                            method: 'POST',
                            body: JSON.stringify({ observation_id: pc.observation_id }),
                          });
                        }
                        invalidateProfileCache(profile);
                        await loadDetail(a.id);
                      } catch (err: any) {
                        setNotice(err?.message || 'Could not update pinned anchor');
                      }
                    }}
                  >
                    {pc.pinned ? 'Unpin' : 'Pin anchor'}
                  </button>
                ) : null}
              </div>
            ))}
          </div>
        </div>

        {/* Videos under this Primary Actress (Side-by-side Face Thumbnail + Sheet Preview Grid Cards) */}
        <h2 style={{ marginBottom: 12 }}>Videos ({detail.videos.length})</h2>
        <div className="video-grid">
          {detail.videos.map((v) => (
            <article key={v.id} className="video-card">
              <div className="video-card-media">
                <div className="video-card-thumb-wrap">
                  <button
                    className="video-card-thumb-btn"
                    onClick={() => onOpenVideo(v.id)}
                    title={`Open details: ${v.title}`}
                  >
                    {v.thumbnail_rel ? (
                      <img src={assetUrl(profile, v.thumbnail_rel, v.updated_at)} alt={v.title} loading="lazy" decoding="async" />
                    ) : (
                      <div className="media-placeholder"><Film size={22} /><span>Thumbnail</span></div>
                    )}
                    <span className="media-chip">{formatDuration(v.duration)}</span>
                    {v.watched && <span className="media-chip-watched">Watched</span>}
                  </button>
                  <WatchProgressBar video={v} />
                </div>
                <button
                  className="video-card-still-btn"
                  onClick={() => {
                    if (v.has_sheet) {
                      openSheetViewerNative(v.id, v.title, profile, epoch)
                        .then((opened) => { if (!opened) onOpenVideo(v.id); })
                        .catch(() => onOpenVideo(v.id));
                    } else {
                      onOpenVideo(v.id);
                    }
                  }}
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
                  ) : v.has_still ? (
                    <img src={stillImageUrl(v.id, v.updated_at)} alt="Accompanying screenshot" loading="lazy" decoding="async" />
                  ) : (
                    <div className="media-placeholder"><Grid size={18} /><span>Sheet</span></div>
                  )}
                  <span className="media-chip" style={{ fontSize: 10 }}>
                    {v.has_sheet ? 'Sheet' : v.has_still ? 'Still' : 'None'}
                  </span>
                </button>
              </div>
              <div className="video-card-body" onClick={() => onOpenVideo(v.id)} style={{ cursor: 'pointer' }}>
                <div className="video-card-title">{v.title}</div>
                <div className="video-card-filename">{v.filename}</div>
                <div className="video-card-meta">
                  <span className="badge">{v.res_bucket.toUpperCase()}</span>
                  <span className="badge">{v.ext.toUpperCase()}</span>
                  {v.rating && <span className="badge badge-green">{v.rating}</span>}
                  {typeof v.centroid_sim === 'number' && (
                    <span
                      className={`badge ${v.is_outlier ? 'badge-danger' : ''}`}
                      data-testid={`centroid-sim-${v.id}`}
                      title="Similarity to this actress centroid"
                    >
                      {v.is_outlier ? 'Outlier' : 'Match'} {v.centroid_sim.toFixed(2)}
                    </span>
                  )}
                </div>
                <button
                  data-testid={`separate-video-${v.id}`}
                  onClick={async (e) => {
                    e.stopPropagation();
                    try {
                      await apiRequest(`/api/actresses/${a.id}/videos/${v.id}/separate`, { method: 'POST' });
                      invalidateProfileCache(profile);
                      await loadDetail(a.id);
                      setNotice('Video separated from this actress.');
                    } catch (err: any) {
                      setNotice(err?.message || 'Could not separate video');
                    }
                  }}
                >
                  Not this person
                </button>
              </div>
            </article>
          ))}
        </div>
        {splitOpen && splitPreview && (
          <div className="panel" data-testid="split-actress-preview" style={{ marginTop: 16 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <h2 style={{ margin: 0 }}>Split actress</h2>
              <button className="btn-quiet" onClick={() => setSplitOpen(false)} aria-label="Close split preview"><X size={16} /></button>
            </div>
            {!splitPreview.can_split ? (
              <p>{splitPreview.reason || 'No distinct groups found.'}</p>
            ) : (
              <>
                <p style={{ color: 'var(--text-secondary)' }}>
                  GFramekeep found {splitPreview.clusters.length} face groups. The largest anchored group stays on this actress.
                </p>
                {splitPreview.clusters.map((cluster, idx) => (
                  <div key={idx} className="glass-well" style={{ marginBottom: 8, padding: 10 }}>
                    <strong>{cluster.label}</strong>
                    <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                      {cluster.video_count} {cluster.video_count === 1 ? 'video' : 'videos'} · intra similarity {cluster.intra_similarity.toFixed(3)}
                    </div>
                    <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
                      {cluster.sample_crops.map((crop) => (
                        <img key={crop} src={assetUrl(profile, crop)} alt="" style={{ width: 48, height: 48, objectFit: 'cover', borderRadius: 4 }} />
                      ))}
                    </div>
                  </div>
                ))}
                <div style={{ display: 'flex', gap: 8 }}>
                  <button
                    className="btn-primary"
                    data-testid="confirm-split-actress"
                    onClick={async () => {
                      try {
                        await apiRequest(`/api/actresses/${a.id}/split`, {
                          method: 'POST',
                          body: JSON.stringify({ clusters: splitPreview.clusters, write_exclusions: true }),
                        });
                        invalidateProfileCache(profile);
                        setSplitOpen(false);
                        await loadDetail(a.id);
                        setNotice('Actress split into separate groups.');
                      } catch (err: any) {
                        setNotice(err?.message || 'Could not split actress');
                      }
                    }}
                  >
                    Confirm split
                  </button>
                  <button onClick={() => setSplitOpen(false)}>Cancel</button>
                </div>
              </>
            )}
          </div>
        )}
        {lookupModals}
      </div>
    );
  }

  // ---- Main Actresses Gallery ----
  return (
    <div className="content-scroll">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: 14, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <h1>Actresses</h1>
          <div style={{ color: 'var(--text-secondary)', fontSize: 13 }}>
            {showGallery && `${total} named and unnamed face groups · `}Sheet-aware visual ensemble grouping
          </div>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <button className="btn-primary" onClick={() => triggerFaceJob('/api/faces/scan-new')}>
            <ScanFace size={14} /> Scan new videos for faces
          </button>
          <select value={scanFolderId} onChange={(e) => setScanFolderId(e.target.value)}>
            <option value="">All folders</option>
            {sources.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
          </select>
          <button onClick={() => triggerFaceJob('/api/faces/scan-folder', scanFolderId ? { source_id: Number(scanFolderId) } : {})}>
            Scan all videos in folder for faces
          </button>
          <button
            onClick={() => triggerFaceJob('/api/faces/auto-group')}
            title="Separates & re-checks misgrouped unlocked videos, then re-groups saved faces using multi-view centroid matching, folder structure, and filename patterns"
          >
            <Sparkles size={14} /> Auto-group saved faces
          </button>
          <button
            data-testid="review-suggested-merges"
            onClick={async () => {
              try {
                const res = await apiRequest<{ items: SuggestedMerge[] }>('/api/actresses/suggested-merges');
                setSuggested(res.items || []);
                setReviewIndex(0);
                setReviewOpen(true);
              } catch (err: any) {
                setNotice(err?.message || 'Could not load suggested merges');
              }
            }}
          >
            Review suggested merges{suggested.length ? ` (${suggested.length})` : ''}
          </button>
        </div>
      </div>

      {notice && <div className="panel panel-notice">{notice}</div>}

      {reviewOpen && (
        <div className="panel" data-testid="suggested-merge-review">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <h2 style={{ margin: 0 }}>Review suggested merges</h2>
            <button className="btn-quiet" onClick={() => setReviewOpen(false)} aria-label="Close review"><X size={16} /></button>
          </div>
          {suggested.length === 0 ? (
            <p style={{ color: 'var(--text-secondary)', margin: 0 }}>No borderline pairs are waiting. Run Auto-group saved faces to refresh suggestions.</p>
          ) : (
            (() => {
              const pair = suggested[Math.min(reviewIndex, suggested.length - 1)];
              const resolve = async (action: 'same_person' | 'different' | 'skip') => {
                try {
                  await apiRequest(`/api/actresses/suggested-merges/${pair.id}/resolve`, {
                    method: 'POST',
                    body: JSON.stringify({ action }),
                  });
                  const next = suggested.filter((item) => item.id !== pair.id);
                  setSuggested(next);
                  setReviewIndex((idx) => Math.min(idx, Math.max(0, next.length - 1)));
                  invalidateProfileCache(profile);
                  if (action === 'same_person') refreshGallery();
                } catch (err: any) {
                  setNotice(err?.message || 'Could not resolve suggestion');
                }
              };
              return (
                <div
                  tabIndex={0}
                  data-testid="suggested-merge-card"
                  onKeyDown={(e) => {
                    if (e.key === 's' || e.key === 'S') { e.preventDefault(); void resolve('same_person'); }
                    if (e.key === 'd' || e.key === 'D') { e.preventDefault(); void resolve('different'); }
                    if (e.key === 'k' || e.key === 'K' || e.key === ' ') { e.preventDefault(); void resolve('skip'); }
                    if (e.key === 'Escape') setReviewOpen(false);
                  }}
                >
                  <div style={{ color: 'var(--text-secondary)', fontSize: 12.5, marginBottom: 8 }}>
                    {reviewIndex + 1} of {suggested.length} · score {pair.score.toFixed(3)} · {pair.reason}
                  </div>
                  <div style={{ display: 'flex', gap: 16, alignItems: 'center', flexWrap: 'wrap' }}>
                    <div>
                      {pair.crop_a ? <img src={assetUrl(profile, pair.crop_a)} alt={pair.name_a} style={{ width: 96, height: 96, objectFit: 'cover', borderRadius: 8 }} /> : <div className="media-placeholder" style={{ width: 96, height: 96 }}>No crop</div>}
                      <div><strong>{pair.name_a}</strong></div>
                      <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>{pair.videos_a} videos</div>
                    </div>
                    <div>
                      {pair.crop_b ? <img src={assetUrl(profile, pair.crop_b)} alt={pair.name_b} style={{ width: 96, height: 96, objectFit: 'cover', borderRadius: 8 }} /> : <div className="media-placeholder" style={{ width: 96, height: 96 }}>No crop</div>}
                      <div><strong>{pair.name_b}</strong></div>
                      <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>{pair.videos_b} videos</div>
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 8, marginTop: 12, flexWrap: 'wrap' }}>
                    <button className="btn-primary" onClick={() => resolve('same_person')}>Same person</button>
                    <button onClick={() => resolve('different')}>Different</button>
                    <button onClick={() => resolve('skip')}>Skip</button>
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 8 }}>Keys: S same person, D different, Space skip.</div>
                </div>
              );
            })()
          )}
        </div>
      )}

      {/* Filter & Merge Bar */}
      <div className="panel" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, padding: '10px 14px' }}>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <input
            type="search"
            placeholder="Filter actresses or aliases…"
            value={searchQuery}
            onChange={(e) => { onSearchQueryChange(e.target.value); onPageChange(1); }}
            style={{ width: 220 }}
          />
          <button
            className={favoritesOnly ? 'btn-primary' : ''}
            onClick={() => { onFavoritesOnlyChange(!favoritesOnly); onPageChange(1); }}
          >
            <Heart size={13} fill={favoritesOnly ? '#ffffff' : 'none'} /> Favorites only
          </button>
          <div className="segmented-glass" role="group" aria-label="Actresses layout mode" data-testid="actress-view-mode-switch">
            <button
              className={actressViewMode === 'small' ? 'is-active' : ''}
              onClick={() => setAndPersistActressViewMode('small')}
              title="Small portrait grid"
            >
              <Grid3x3 size={13} /> Small
            </button>
            <button
              className={actressViewMode === 'medium' ? 'is-active' : ''}
              onClick={() => setAndPersistActressViewMode('medium')}
              title="Medium portrait grid"
            >
              <Grid2x2 size={13} /> Medium
            </button>
            <button
              className={actressViewMode === 'large' ? 'is-active' : ''}
              onClick={() => setAndPersistActressViewMode('large')}
              title="Large portrait grid"
            >
              <Maximize2 size={13} /> Large
            </button>
            <button
              className={actressViewMode === 'list' ? 'is-active' : ''}
              onClick={() => setAndPersistActressViewMode('list')}
              title="Compact list view"
            >
              <List size={13} /> List
            </button>
          </div>
          {mergeSelected.length > 0 && (
            <button
              className="btn-primary"
              disabled={mergeSelected.length !== 2}
              onClick={handleMergeSelected}
            >
              <Merge size={14} /> Merge selected ({mergeSelected.length}/2)
            </button>
          )}
        </div>

        {/* Optional Online Performer Search Toggle */}
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12.5 }}>
            <input
              type="checkbox"
              checked={Boolean(lookupStatus?.enabled)}
              onChange={async (e) => {
                try {
                  const st = await apiRequest<{ enabled: boolean; has_api_key: boolean }>('/api/actresses/online-lookup/settings', {
                    method: 'POST',
                    body: JSON.stringify({ enabled: e.target.checked }),
                  });
                  setLookupStatus(st);
                } catch (err: any) {
                  setNotice(err?.message || 'Could not update online lookup setting');
                }
              }}
            />
            Online performer search (Google Vision + Wikidata)
          </label>
          {lookupStatus?.enabled && (
            <>
              <input
                type="password"
                placeholder={lookupStatus.has_api_key ? 'API key saved (update…)' : 'Google Vision API key'}
                value={lookupKeyInput}
                onChange={(e) => setLookupKeyInput(e.target.value)}
                style={{ width: 185, padding: '4px 8px' }}
              />
              <button onClick={async () => {
                if (!lookupKeyInput.trim()) return;
                try {
                  const st = await apiRequest<{ enabled: boolean; has_api_key: boolean }>('/api/actresses/online-lookup/settings', {
                    method: 'POST',
                    body: JSON.stringify({ api_key: lookupKeyInput.trim() }),
                  });
                  setLookupStatus(st);
                  setLookupKeyInput('');
                  setNotice('Google Cloud Vision API key stored securely in this profile.');
                } catch (err: any) {
                  setNotice(err?.message || 'Could not save API key');
                }
              }}>Save key</button>
            </>
          )}
        </div>
      </div>

      {/* Gallery Grid / List */}
      <CatalogueStatus state={searchPending ? 'loading' : galleryState} list="actresses" onRetry={refreshGallery} />
      {!showGallery ? null : items.length === 0 ? (
        <div className="panel" style={{ textAlign: 'center', padding: 40 }}>
          <Users size={28} style={{ color: 'var(--text-muted)', marginBottom: 8 }} />
          <h2 style={{ marginBottom: 6 }}>No actresses match right now</h2>
          <p style={{ color: 'var(--text-secondary)', marginTop: 0 }}>
            Run <strong>Scan new videos for faces</strong> to detect performers, or clear your search and favorites filter.
          </p>
        </div>
      ) : (
      <div
        className={actressViewMode === 'list' ? 'actress-list-view' : `actress-grid grid-${actressViewMode}`}
        data-testid="actresses-collection-container"
      >
        {items.map((act) => {
          const isSel = mergeSelected.includes(act.id);
          return (
            <div key={act.id} className={`${actressViewMode === 'list' ? 'actress-list-row' : 'actress-card'} ${isSel ? 'selected-merge' : ''}`}>
              <div className="actress-portrait" onClick={() => onSelectActress(act.id)}>
                {act.cover_asset_rel ? (
                  <img src={assetUrl(profile, act.cover_asset_rel, act.cover_asset_rel)} alt={act.display_name} loading="lazy" decoding="async" />
                ) : (
                  <div className="media-placeholder"><Users size={24} /></div>
                )}
                <span className="media-chip">{act.video_count} {act.video_count === 1 ? 'video' : 'videos'}</span>
              </div>
              <div className="actress-card-body">
                <div className="actress-name-row">
                  {renamingId === act.id ? (
                    <div style={{ display: 'flex', gap: 4, width: '100%' }}>
                      <input
                        type="text"
                        value={renameDraft}
                        onChange={(e) => setRenameDraft(e.target.value)}
                        onKeyDown={(e) => e.key === 'Enter' && handleRenameSubmit(act.id)}
                        style={{ flex: 1, minWidth: 0, padding: '3px 6px' }}
                        autoFocus
                      />
                      <button style={{ padding: '3px 6px' }} onClick={() => handleRenameSubmit(act.id)}><Check size={12} /></button>
                    </div>
                  ) : (
                    <>
                      <strong
                        onClick={() => onSelectActress(act.id)}
                        style={{ cursor: 'pointer', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
                      >
                        {act.display_name}
                      </strong>
                      <button
                        className="btn-quiet"
                        style={{ padding: '3px 6px', fontSize: 12 }}
                        onClick={() => { setRenamingId(act.id); setRenameDraft(act.name || ''); }}
                      >
                        <Pencil size={12} /> Rename
                      </button>
                    </>
                  )}
                </div>
                {act.aliases.length > 0 && (
                  <div style={{ fontSize: 11.5, color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                    aka {act.aliases.join(', ')}
                  </div>
                )}
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 2 }}>
                  <button className="btn-quiet" style={{ padding: '4px 6px' }} onClick={() => handleToggleFav(act)}>
                    <Heart size={14} fill={act.is_favorite ? 'var(--accent-rose)' : 'none'} color={act.is_favorite ? 'var(--accent-rose)' : undefined} />
                  </button>
                  <button
                    className={isSel ? 'btn-primary' : ''}
                    style={{ padding: '4px 8px', fontSize: 11.5 }}
                    onClick={() => handleToggleMergeSelect(act.id)}
                  >
                    {isSel ? 'Selected for merge' : 'Select to merge'}
                  </button>
                </div>
              </div>
            </div>
          );
        })}
      </div>
      )}

      {/* Pagination Bar */}
      {showGallery && <div className="pagination-bar" data-testid="actress-pagination">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span>Per page:</span>
          <select value={pageSize} onChange={(e) => { onPageSizeChange(Number(e.target.value) as PageSize); onPageChange(1); }}>
            {PAGE_SIZE_OPTIONS.map((ps) => <option key={ps} value={ps}>{ps}</option>)}
          </select>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button disabled={page <= 1} onClick={() => onPageChange(page - 1)}>Previous</button>
          <span data-testid="actress-page-indicator">Page {page} of {totalPages}</span>
          <button disabled={page >= totalPages} onClick={() => onPageChange(page + 1)}>Next</button>
        </div>
      </div>}

      {lookupModals}
    </div>
  );
};
