import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity, Bookmark, BookmarkPlus, Copy, Eye, EyeOff, Film, Folder, Grid, Grid2x2, Grid3x3, Image,
  Layers, LayoutGrid, List, Lock, Maximize2, Monitor, Moon, Play, Search, Shield, SlidersHorizontal,
  Smartphone, Sparkles, Sun, Tag, Users, X,
} from 'lucide-react';
import {
  apiRequest, assetUrl, closeAllSheetWindowsNative, formatDuration, getApiBase,
  openSheetViewerNative, setClientSession, setMinimizeToTrayNative, sheetImageUrl, stillImageUrl, withIpcToken,
} from './api/client';
import { clearAllClientCaches, fetchCachedPage, getCachedPage, invalidateProfileCache, type CataloguePage } from './api/cache';
import {
  PAGE_SIZE_OPTIONS,
  RATING_OPTIONS,
  type ActressFacet,
  type CatalogueFilterState,
  type DownloadStatus,
  type JobRecord,
  type LegacyInfo,
  type PageSize,
  type ProfileId,
  type ProfileState,
  type SavedCollection,
  type SourceFolder,
  type VideoItem,
} from './types';
import { SheetViewerWindow } from './components/SheetViewerWindow';
import { CatalogueStatus, type PageState } from './components/CatalogueStatus';
import { JobStatusView } from './components/JobStatusView';
import { VideoDetailView } from './components/VideoDetailView';
import { VideoPlayerModal } from './components/VideoPlayerModal';
import { WatchProgressBar } from './components/WatchProgressBar';
import { VideoHoverThumb } from './components/VideoHoverThumb';
import { VideoQuickDrawer } from './components/VideoQuickDrawer';
import { ActressesView } from './components/ActressesView';
import { AISettingsView } from './components/AISettingsView';
import { DuplicatesView } from './components/DuplicatesView';
import { CompanionView } from './components/CompanionView';
import { FoldersView } from './components/FoldersView';
import {
  DeleteConfirmModal, LegacyMigrationModal, ProfileSwitchModal, SaveCollectionModal, type DeleteTarget,
} from './components/Modals';

type NavTab = 'videos' | 'folders' | 'actresses' | 'duplicates' | 'ai' | 'companion' | 'jobs';

const DEFAULT_FILTERS: CatalogueFilterState = {
  q: '',
  source_id: null,
  keyword: '',
  ext: '',
  duration_min: '',
  duration_max: '',
  resolution: '',
  actress_id: null,
  uncredited: false,
  watched: '',
  rating: '',
  sort_by: 'recent',
  sort_dir: 'desc',
  group_by_actress: false,
  continue_watching: false,
};

interface NavSnapshot {
  tab: NavTab;
  filters: CatalogueFilterState;
  videoPage: number;
  videoPageSize: PageSize;
  actressPage: number;
  actressPageSize: PageSize;
  actressFavOnly: boolean;
  actressSearch: string;
  selectedActressId: number | null;
  selectedVideoId: number | null;
  scrollY: number;
}

interface VideoFacets {
  formats: string[];
  keywords: Array<{ tag: string; count: number }>;
  actresses: ActressFacet[];
  pending_tag_count: number;
}

type VideoPage = CataloguePage<VideoItem> & { facets?: VideoFacets };

export const App: React.FC = () => {
  // Check if opened as dedicated Windows Tauri Sheet Viewer window
  const urlParams = typeof window !== 'undefined' ? new URLSearchParams(window.location.search) : new URLSearchParams();
  const sheetWindowVideoId = urlParams.get('sheetVideoId');
  if (sheetWindowVideoId) {
    return (
      <SheetViewerWindow
        videoId={Number(sheetWindowVideoId)}
        title={urlParams.get('title') || `Sheet #${sheetWindowVideoId}`}
        profile={(urlParams.get('profile') as ProfileId) || 'default'}
        epoch={Number(urlParams.get('epoch') || '1')}
      />
    );
  }

  const [profileState, setProfileState] = useState<ProfileState>({
    profile: 'default',
    epoch: 1,
    superuser_initialized: false,
    superuser_unlocked: false,
  });
  const [legacyInfo, setLegacyInfo] = useState<LegacyInfo | null>(null);
  const [showProfileModal, setShowProfileModal] = useState(false);

  const [tab, setTab] = useState<NavTab>('videos');
  const [filters, setFilters] = useState<CatalogueFilterState>(DEFAULT_FILTERS);
  const [showFilters, setShowFilters] = useState(false);

  // Videos pagination (strictly preserved across job progress & refresh events!)
  const [videoPage, setVideoPage] = useState(1);
  const [videoPageSize, setVideoPageSize] = useState<PageSize>(48);
  const [videos, setVideos] = useState<VideoItem[]>([]);
  const [videoState, setVideoState] = useState<PageState>('loading');
  const [videoTotal, setVideoTotal] = useState(0);
  const [videoTotalPages, setVideoTotalPages] = useState(1);
  const [facets, setFacets] = useState<VideoFacets>({
    formats: [],
    keywords: [],
    actresses: [],
    pending_tag_count: 0,
  });

  // Actresses pagination (strictly preserved across job progress & refresh events!)
  const [actressPage, setActressPage] = useState(1);
  const [actressPageSize, setActressPageSize] = useState<PageSize>(48);
  const [actressFavOnly, setActressFavOnly] = useState(false);
  const [actressSearch, setActressSearch] = useState('');
  const [selectedActressId, setSelectedActressId] = useState<number | null>(null);

  // Detail & Lightbox states
  const [selectedVideoId, setSelectedVideoId] = useState<number | null>(null);
  const [playingVideo, setPlayingVideo] = useState<VideoItem | null>(null);
  const [navStack, setNavStack] = useState<NavSnapshot[]>([]);
  const [inlineSheet, setInlineSheet] = useState<{ videoId: number; title: string } | null>(null);
  const [stillPreview, setStillPreview] = useState<{ id: number; v?: string | number } | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<DeleteTarget | null>(null);
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [lastSelectedId, setLastSelectedId] = useState<number | null>(null);
  const [focusedVideoId, setFocusedVideoId] = useState<number | null>(null);
  const [drawerVideoId, setDrawerVideoId] = useState<number | null>(null);
  const [batchTag, setBatchTag] = useState('');
  const [batchActressId, setBatchActressId] = useState('');
  const [showSaveCollectionModal, setShowSaveCollectionModal] = useState(false);

  // Shared collections, sources, jobs, downloads, toasts
  const [appVersion, setAppVersion] = useState('1.0.7');
  const [profileSwitching, setProfileSwitching] = useState(false);
  const [backendReady, setBackendReady] = useState(false);
  const [sseConnected, setSseConnected] = useState(false);
  const [themeMode, setThemeMode] = useState<'light' | 'dark' | 'system'>(() => {
    try {
      const saved = typeof window !== 'undefined' ? window.localStorage.getItem('fk_theme_mode') : null;
      if (saved === 'light' || saved === 'dark' || saved === 'system') return saved;
      return 'light';
    } catch {
      return 'light';
    }
  });
  const setAndPersistThemeMode = (mode: 'light' | 'dark' | 'system') => {
    setThemeMode(mode);
    try { window.localStorage.setItem('fk_theme_mode', mode); } catch { /* ignore */ }
  };
  useEffect(() => {
    const apply = () => {
      const prefersDark = typeof window !== 'undefined'
        && typeof window.matchMedia === 'function'
        && window.matchMedia('(prefers-color-scheme: dark)').matches;
      const resolved = themeMode === 'system' ? (prefersDark ? 'dark' : 'light') : themeMode;
      document.documentElement.dataset.theme = resolved;
    };
    apply();
    if (themeMode !== 'system' || typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return;
    }
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const handler = () => apply();
    mq.addEventListener?.('change', handler);
    return () => mq.removeEventListener?.('change', handler);
  }, [themeMode]);
  const [videoViewMode, setVideoViewMode] = useState<'small' | 'medium' | 'large' | 'list'>(() => {
    try {
      const saved = typeof window !== 'undefined' ? window.localStorage.getItem('fk_video_view_mode') : null;
      if (saved === 'small' || saved === 'medium' || saved === 'large' || saved === 'list') return saved;
      return 'medium';
    } catch {
      return 'medium';
    }
  });
  const setAndPersistViewMode = (mode: 'small' | 'medium' | 'large' | 'list') => {
    setVideoViewMode(mode);
    try { window.localStorage.setItem('fk_video_view_mode', mode); } catch { /* ignore */ }
  };
  const [sources, setSources] = useState<SourceFolder[]>([]);
  const [collections, setCollections] = useState<SavedCollection[]>([]);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [downloadUpdates, setDownloadUpdates] = useState<Record<string, DownloadStatus>>({});
  const [refreshToken, setRefreshToken] = useState(0);
  const [bannerNotice, setBannerNotice] = useState('');
  const [toasts, setToasts] = useState<Array<{ id: number; text: string; tone?: 'ok' | 'err' }>>([]);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const toastSeqRef = useRef(0);

  const pushToast = useCallback((text: string, tone: 'ok' | 'err' = 'ok') => {
    const id = ++toastSeqRef.current;
    setToasts((prev) => [...prev.slice(-3), { id, text, tone }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3600);
  }, []);

  // Refs for stale-response prevention, prefetching & scroll restoration
  const videoSeqRef = useRef(0);
  const videoAbortRef = useRef<AbortController | null>(null);
  const videoPrefetchTimerRef = useRef<number | null>(null);
  const sideMetaSeqRef = useRef(0);
  const lastFacetKeyRef = useRef('');
  const facetsPopulatedRef = useRef(false);
  const navStackRef = useRef<NavSnapshot[]>([]);
  const contentScrollRef = useRef<HTMLDivElement | null>(null);
  const pendingScrollYRef = useRef<number | null>(null);

  const profile = profileState.profile;
  const epoch = profileState.epoch;

  // Debounce live search query to prevent request floods while typing
  const [debouncedQ, setDebouncedQ] = useState(filters.q);
  const searchPending = debouncedQ !== filters.q;
  const showVideos = !searchPending && (videoState === 'ready' || videoState === 'stale');
  useEffect(() => {
    const trimmed = filters.q;
    if (!trimmed) {
      setDebouncedQ('');
      return;
    }
    const timer = window.setTimeout(() => setDebouncedQ(trimmed), 180);
    return () => window.clearTimeout(timer);
  }, [filters.q]);

  const hydrateHealth = useCallback(async () => {
    const h = await apiRequest<any>('/api/health', { skipEpochHeaders: true });
    if (h.version) setAppVersion(h.version);
    if (h.pc_session) {
      setClientSession(h.pc_session.profile, h.pc_session.epoch);
      setProfileState(h.pc_session);
    }
    if (h.legacy?.detected) {
      setLegacyInfo(h.legacy);
    } else {
      setLegacyInfo(null);
    }
    apiRequest<any>('/api/companion/settings', { skipEpochHeaders: true })
      .then((cs) => {
        if (typeof cs?.remote?.minimize_to_tray === 'boolean') {
          setMinimizeToTrayNative(cs.remote.minimize_to_tray);
        }
      })
      .catch(() => {});
    return h;
  }, []);

  // Initial launch hydration — reads saved state ONLY (zero auto-scans!), retrying briefly if worker is still starting
  const [backendConnecting, setBackendConnecting] = useState(false);
  useEffect(() => {
    let cancelled = false;
    let attempt = 0;
    let retryTimer: number | null = null;
    const connect = async () => {
      try {
        await hydrateHealth();
        if (cancelled) return;
        setBackendConnecting(false);
        setBackendReady(true);
        setRefreshToken((t) => t + 1);
      } catch {
        if (cancelled) return;
        attempt += 1;
        setBackendConnecting(true);
        if (attempt < 40) {
          retryTimer = window.setTimeout(connect, 350);
        }
      }
    };
    connect();
    return () => {
      cancelled = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
    };
  }, [hydrateHealth]);

  const loadSideMetadata = useCallback(async () => {
    if (!backendReady) return;
    const seq = ++sideMetaSeqRef.current;
    try {
      const [srcRes, colRes, jobRes] = await Promise.all([
        apiRequest<{ sources: SourceFolder[] }>('/api/sources'),
        apiRequest<{ collections: SavedCollection[] }>('/api/collections'),
        apiRequest<{ jobs: JobRecord[] }>('/api/jobs'),
      ]);
      if (seq !== sideMetaSeqRef.current) return;
      setSources(srcRes.sources || []);
      setCollections(colRes.collections || []);
      setJobs(jobRes.jobs || []);
    } catch {
      // Ignore stale epoch errors cleanly
    }
  }, [backendReady, profile, epoch]);

  useEffect(() => {
    if (!backendReady) return;
    setClientSession(profile, epoch);
    loadSideMetadata();
  }, [backendReady, profile, epoch, refreshToken, loadSideMetadata]);

  // Live SSE event subscription scoped to active (profile, epoch)
  useEffect(() => {
    if (!backendReady || typeof EventSource === 'undefined') return;
    const es = new EventSource(
      withIpcToken(`${getApiBase()}/api/events?profile=${encodeURIComponent(profile)}&epoch=${epoch}`),
    );
    es.onopen = () => setSseConnected(true);
    es.onerror = () => setSseConnected(false);
    es.addEventListener('job_update', (evt: MessageEvent) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.profile !== profile) return;
        const rec = msg.data as JobRecord;
        setJobs((prev) => [rec, ...prev.filter((j) => j.id !== rec.id)].slice(0, 30));
      } catch {
        // ignore
      }
    });
    es.addEventListener('download_update', (evt: MessageEvent) => {
      try {
        const msg = JSON.parse(evt.data);
        const dl = msg.data as DownloadStatus;
        setDownloadUpdates((prev) => ({ ...prev, [dl.pack_id]: dl }));
      } catch {
        // ignore
      }
    });
    es.addEventListener('jobs_cleared', (evt: MessageEvent) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.profile !== profile) return;
        loadSideMetadata();
      } catch {
        // ignore
      }
    });
    es.addEventListener('catalogue_refresh', (evt: MessageEvent) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.profile !== profile) return;
        invalidateProfileCache(profile);
        // Increment refreshToken WITHOUT changing videoPage or actressPage!
        setRefreshToken((t) => t + 1);
      } catch {
        // ignore
      }
    });
    return () => {
      setSseConnected(false);
      es.close();
    };
  }, [backendReady, profile, epoch, loadSideMetadata]);

  // Fallback polling when background jobs are active and SSE is disconnected
  const hasRunningJobs = jobs.some((j) => j.status === 'running' || j.status === 'queued');
  useEffect(() => {
    if (!backendReady || !hasRunningJobs || sseConnected) return;
    let cancelled = false;
    let pollSeq = 0;
    const timer = setInterval(() => {
      const seq = ++pollSeq;
      apiRequest<{ jobs: JobRecord[] }>('/api/jobs')
        .then((res) => {
          if (cancelled || seq !== pollSeq) return;
          const next = res.jobs || [];
          setJobs(next);
          if (!next.some((j) => j.status === 'running' || j.status === 'queued')) {
            setRefreshToken((t) => t + 1);
          }
        })
        .catch(() => {});
    }, 2500);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [backendReady, hasRunningJobs, sseConnected, profile, epoch]);

  // Quietly refresh sidebar video count when catalogue updates arrive while browsing another tab
  useEffect(() => {
    if (!backendReady || (tab === 'videos' && selectedVideoId === null)) return;
    let cancelled = false;
    apiRequest<{ total: number }>('/api/videos?page=1&page_size=24&include_facets=false')
      .then((res) => {
        if (!cancelled && typeof res?.total === 'number') setVideoTotal(res.total);
      })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [backendReady, profile, epoch, refreshToken, tab, selectedVideoId]);

  // Fetch paginated catalogue videos with ETag LRU cache, prefetch, AbortController & sequence guard!
  const buildVideosPath = useCallback((targetPage: number, includeFacets = true) => {
    const params = new URLSearchParams({
      page: String(targetPage),
      page_size: String(videoPageSize),
      sort_by: filters.continue_watching ? 'continue_watching' : filters.sort_by,
      sort_dir: filters.sort_dir,
      group_by_actress: filters.group_by_actress ? 'true' : 'false',
    });
    if (filters.continue_watching || filters.sort_by === 'continue_watching') {
      params.set('continue_watching', 'true');
    }
    if (!includeFacets) params.set('include_facets', 'false');
    if (debouncedQ.trim()) params.set('q', debouncedQ.trim());
    if (filters.source_id !== null) params.set('source_id', String(filters.source_id));
    if (filters.keyword) params.set('keyword', filters.keyword);
    if (filters.ext) params.set('ext', filters.ext);
    if (filters.duration_min) params.set('duration_min', filters.duration_min);
    if (filters.duration_max) params.set('duration_max', filters.duration_max);
    if (filters.resolution) params.set('resolution', filters.resolution);
    if (filters.uncredited) params.set('uncredited', 'true');
    else if (filters.actress_id !== null) params.set('actress_id', String(filters.actress_id));
    if (filters.watched) params.set('watched', filters.watched);
    if (filters.rating) params.set('rating', filters.rating);
    return `/api/videos?${params.toString()}`;
  }, [
    videoPageSize,
    debouncedQ,
    filters.sort_by,
    filters.sort_dir,
    filters.group_by_actress,
    filters.continue_watching,
    filters.source_id,
    filters.keyword,
    filters.ext,
    filters.duration_min,
    filters.duration_max,
    filters.resolution,
    filters.uncredited,
    filters.actress_id,
    filters.watched,
    filters.rating,
  ]);

  const fetchVideos = useCallback(async () => {
    if (!backendReady) return;
    videoAbortRef.current?.abort();
    const ac = new AbortController();
    videoAbortRef.current = ac;
    const seq = ++videoSeqRef.current;

    const facetKey = JSON.stringify([profile, epoch, refreshToken, debouncedQ, filters.source_id, filters.keyword, filters.ext, filters.duration_min, filters.duration_max, filters.resolution, filters.actress_id, filters.uncredited, filters.watched, filters.rating, filters.continue_watching]);
    const includeFacets = videoPage === 1 || !facetsPopulatedRef.current || lastFacetKeyRef.current !== facetKey;
    const reqPath = buildVideosPath(videoPage, includeFacets);
    const cached = getCachedPage<VideoPage>(profile, epoch, reqPath);
    setVideoState(cached ? 'ready' : 'loading');
    if (cached) {
      setVideos(cached.data.items || []);
      setVideoTotal(cached.data.total || 0);
      setVideoTotalPages(cached.data.total_pages || 1);
      if (cached.data.facets) {
        setFacets(cached.data.facets);
        facetsPopulatedRef.current = true;
        lastFacetKeyRef.current = facetKey;
      }
    }

    try {
      const result = await fetchCachedPage<VideoPage>(profile, epoch, reqPath, { signal: ac.signal });
      // Drop stale responses from earlier search queries or previous profiles!
      if (seq !== videoSeqRef.current) return;
      const res = result.data;
      const totalPagesNow = Math.max(1, Number(res.total_pages || 1));
      if (videoPage > totalPagesNow) {
        setVideoPage(totalPagesNow);
        return;
      }
      setVideoState('ready');
      if (!result.notModified) {
        setVideos(res.items || []);
        setVideoTotal(res.total || 0);
        setVideoTotalPages(totalPagesNow);
        if (res.facets) {
          setFacets(res.facets);
          facetsPopulatedRef.current = true;
          lastFacetKeyRef.current = facetKey;
        }
      }

      // Restore scroll position after Back navigation completes rendering (only after actual fresh response completes)
      if (pendingScrollYRef.current !== null && !ac.signal.aborted) {
        const y = pendingScrollYRef.current;
        pendingScrollYRef.current = null;
        requestAnimationFrame(() => {
          if (contentScrollRef.current) contentScrollRef.current.scrollTop = y;
        });
      }

      // Quietly prefetch next page into LRU cache
      if (videoPrefetchTimerRef.current) {
        window.clearTimeout(videoPrefetchTimerRef.current);
        videoPrefetchTimerRef.current = null;
      }
      if (videoPage < totalPagesNow && !debouncedQ.trim()) {
        const nextPath = buildVideosPath(videoPage + 1, false);
        videoPrefetchTimerRef.current = window.setTimeout(() => {
          fetchCachedPage(profile, epoch, nextPath, { signal: ac.signal }).catch(() => {});
        }, 180);
      }
    } catch {
      if (ac.signal.aborted || seq !== videoSeqRef.current) return;
      setVideoState(cached ? 'stale' : 'error');
    }
  }, [backendReady, profile, epoch, videoPage, refreshToken, buildVideosPath, debouncedQ]);

  useEffect(() => {
    if (tab !== 'videos' || selectedVideoId !== null) return;
    if (searchPending) {
      setVideoState('loading');
      return;
    }
    fetchVideos();
    return () => {
      videoAbortRef.current?.abort();
      if (videoPrefetchTimerRef.current) window.clearTimeout(videoPrefetchTimerRef.current);
    };
  }, [tab, selectedVideoId, searchPending, fetchVideos]);

  const clearVideoSelection = () => {
    setSelectedIds([]);
    setLastSelectedId(null);
  };

  const updateFilter = <K extends keyof CatalogueFilterState>(key: K, value: CatalogueFilterState[K]) => {
    setFilters((prev) => ({ ...prev, [key]: value }));
    if (key === 'q' && !String(value)) setDebouncedQ('');
    setVideoPage(1);
    clearVideoSelection();
  };

  useEffect(() => {
    clearVideoSelection();
  }, [debouncedQ, filters, videoPage]);

  // Profile switching with strict isolation & immediate stale-state clearing
  const applySwitchedProfile = (next: ProfileState) => {
    videoAbortRef.current?.abort();
    videoSeqRef.current += 1;
    if (videoPrefetchTimerRef.current) {
      window.clearTimeout(videoPrefetchTimerRef.current);
      videoPrefetchTimerRef.current = null;
    }
    clearAllClientCaches();
    lastFacetKeyRef.current = '';
    sideMetaSeqRef.current += 1;
    closeAllSheetWindowsNative();
    setInlineSheet(null);
    setStillPreview(null);
    setDeleteTarget(null);
    setShowSaveCollectionModal(false);
    setBannerNotice('');
    setClientSession(next.profile, next.epoch);
    setProfileState(next);
    setVideoState('loading');
    setVideos([]);
    setVideoTotal(0);
    setVideoTotalPages(1);
    setFacets({ formats: [], keywords: [], actresses: [], pending_tag_count: 0 });
    facetsPopulatedRef.current = false;
    lastFacetKeyRef.current = '';
    setSources([]);
    setCollections([]);
    setJobs([]);
    setDownloadUpdates({});
    setSelectedVideoId(null);
    setSelectedActressId(null);
    setSelectedIds([]);
    setLastSelectedId(null);
    setFocusedVideoId(null);
    setDrawerVideoId(null);
    setActressSearch('');
    setActressFavOnly(false);
    navStackRef.current = [];
    setNavStack([]);
    setVideoPage(1);
    setActressPage(1);
    setFilters(DEFAULT_FILTERS);
    setDebouncedQ('');
    setRefreshToken((t) => t + 1);
  };

  const handleSwitchToDefault = async () => {
    if (profileSwitching) return;
    setProfileSwitching(true);
    try {
      const next = await apiRequest<ProfileState & { cancelled_jobs?: number }>('/api/profiles/switch', {
        method: 'POST',
        skipEpochHeaders: true,
        body: JSON.stringify({ profile: 'default' }),
      });
      applySwitchedProfile(next);
      if (next.cancelled_jobs && next.cancelled_jobs > 0) {
        pushToast(`Switched to Default (locked Super User and cancelled ${next.cancelled_jobs} active job${next.cancelled_jobs === 1 ? '' : 's'}).`);
      } else {
        pushToast('Switched to Default profile.');
      }
    } catch (err: any) {
      pushToast(err?.message || 'Could not switch to Default profile.', 'err');
    } finally {
      setProfileSwitching(false);
    }
  };

  const handleLockSuperUser = useCallback(async () => {
    if (profileSwitching) return;
    setProfileSwitching(true);
    try {
      const next = await apiRequest<ProfileState & { cancelled_jobs?: number }>('/api/profiles/superuser/lock', {
        method: 'POST',
        skipEpochHeaders: true,
      });
      applySwitchedProfile(next);
      if (next.cancelled_jobs && next.cancelled_jobs > 0) {
        pushToast(`Super User locked (cancelled ${next.cancelled_jobs} active job${next.cancelled_jobs === 1 ? '' : 's'}).`);
      } else {
        pushToast('Super User locked.');
      }
    } catch (err: any) {
      pushToast(err?.message || 'Could not lock Super User.', 'err');
    } finally {
      setProfileSwitching(false);
    }
  }, [profileSwitching, pushToast]);

  // Ctrl+Shift+L quick-lock shortcut for Super User (ignores editable text inputs)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (profile !== 'superuser') return;
      if (!(e.ctrlKey && e.shiftKey && e.key.toLowerCase() === 'l')) return;
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) {
        return;
      }
      e.preventDefault();
      handleLockSuperUser();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [profile, handleLockSuperUser]);

  // Snapshot-backed navigation so Back restores EXACT search, filters, sort, page, and scroll position!
  useEffect(() => {
    navStackRef.current = navStack;
  }, [navStack]);

  const pushSnapshot = () => {
    const snap: NavSnapshot = {
      tab,
      filters: { ...filters },
      videoPage,
      videoPageSize,
      actressPage,
      actressPageSize,
      actressFavOnly,
      actressSearch,
      selectedActressId,
      selectedVideoId,
      scrollY: contentScrollRef.current?.scrollTop ?? 0,
    };
    const nextStack = [...navStackRef.current, snap];
    navStackRef.current = nextStack;
    setNavStack(nextStack);
  };

  const handleOpenVideo = (videoId: number) => {
    pushSnapshot();
    setSelectedVideoId(videoId);
  };

  const handleOpenActressFromVideo = (actressId: number) => {
    pushSnapshot();
    setSelectedVideoId(null);
    setTab('actresses');
    setSelectedActressId(actressId);
  };

  const handleOpenActressFromGallery = (actressId: number | null) => {
    if (actressId !== null) {
      pushSnapshot();
      setSelectedActressId(actressId);
    } else {
      handleBack();
    }
  };

  const handleBack = useCallback(() => {
    const prev = navStackRef.current;
    if (prev.length === 0) {
      setSelectedVideoId(null);
      setSelectedActressId(null);
      return;
    }
    const last = prev[prev.length - 1];
    const nextStack = prev.slice(0, -1);
    navStackRef.current = nextStack;
    setNavStack(nextStack);
    setTab(last.tab);
    setFilters(last.filters);
    setDebouncedQ(last.filters.q);
    setVideoPage(last.videoPage);
    setVideoPageSize(last.videoPageSize);
    setActressPage(last.actressPage);
    setActressPageSize(last.actressPageSize);
    setActressFavOnly(last.actressFavOnly);
    setActressSearch(last.actressSearch);
    setSelectedActressId(last.selectedActressId);
    setSelectedVideoId(last.selectedVideoId);
    pendingScrollYRef.current = last.scrollY;
  }, []);

  // Global keyboard shortcuts: '/' focuses catalogue search; 'Escape' dismisses lightbox overlays or goes Back.
  // Modals (ProfileSwitch, DeleteConfirm, SaveCollection, LegacyMigration) handle their own capture-phase Escape with !busy guards.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isEditable =
        target &&
        (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable);

      if (e.key === '/' && !isEditable && tab === 'videos' && selectedVideoId === null) {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (e.key === 'Escape') {
        if (playingVideo) setPlayingVideo(null);
        else if (stillPreview !== null) setStillPreview(null);
        else if (inlineSheet) setInlineSheet(null);
        else if (showSaveCollectionModal || deleteTarget || showProfileModal || legacyInfo?.detected) return;
        else if (drawerVideoId !== null) setDrawerVideoId(null);
        else if (selectedIds.length > 0) setSelectedIds([]);
        else if (selectedVideoId !== null || selectedActressId !== null) handleBack();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [tab, selectedVideoId, selectedActressId, stillPreview, inlineSheet, playingVideo, showSaveCollectionModal, deleteTarget, showProfileModal, legacyInfo?.detected, handleBack, drawerVideoId, selectedIds.length]);

  const handleSaveCollection = () => {
    setShowSaveCollectionModal(true);
  };

  const handleApplyCollection = (col: SavedCollection) => {
    setSelectedVideoId(null);
    setSelectedActressId(null);
    setTab('videos');
    const nextFilters = { ...DEFAULT_FILTERS, ...col.filters };
    setFilters(nextFilters);
    setDebouncedQ(nextFilters.q);
    setVideoPage(1);
  };

  const handleBulkApplyPending = async () => {
    try {
      const res = await apiRequest<{ applied_count: number }>('/api/tags/bulk-apply', {
        method: 'POST',
        body: JSON.stringify({}),
      });
      invalidateProfileCache(profile, true);
      const msg = `Applied ${res.applied_count} eligible detected keywords.`;
      setBannerNotice(msg);
      pushToast(msg);
      setRefreshToken((t) => t + 1);
    } catch (err: any) {
      pushToast(err?.message || 'Failed to apply detected keywords', 'err');
    }
  };

  // Active filter chips for quick inspection and one-click clearing
  const activeFilterChips: Array<{ key: string; label: string; clear: () => void }> = [];
  if (filters.q.trim()) activeFilterChips.push({ key: 'q', label: `Search: "${filters.q.trim()}"`, clear: () => updateFilter('q', '') });
  if (filters.source_id !== null) {
    const sname = sources.find((s) => s.id === filters.source_id)?.name || `Folder #${filters.source_id}`;
    activeFilterChips.push({ key: 'src', label: `Folder: ${sname}`, clear: () => updateFilter('source_id', null) });
  }
  if (filters.keyword) activeFilterChips.push({ key: 'kw', label: `Tag: ${filters.keyword}`, clear: () => updateFilter('keyword', '') });
  if (filters.ext) activeFilterChips.push({ key: 'ext', label: `Format: ${filters.ext.toUpperCase()}`, clear: () => updateFilter('ext', '') });
  if (filters.resolution) activeFilterChips.push({ key: 'res', label: `Res: ${filters.resolution.toUpperCase()}`, clear: () => updateFilter('resolution', '') });
  if (filters.uncredited) {
    activeFilterChips.push({ key: 'uncred', label: 'Actress: Uncredited only', clear: () => updateFilter('uncredited', false) });
  } else if (filters.actress_id !== null) {
    const aname = (facets.actresses || []).find((a) => a.id === filters.actress_id)?.display_name || `Actress #${filters.actress_id}`;
    activeFilterChips.push({ key: 'act', label: `Actress: ${aname}`, clear: () => updateFilter('actress_id', null) });
  }
  if (filters.watched) activeFilterChips.push({ key: 'watch', label: filters.watched === 'watched' ? 'Watched only' : 'Unwatched only', clear: () => updateFilter('watched', '') });
  if (filters.rating) activeFilterChips.push({ key: 'rate', label: `Rating: ${filters.rating}`, clear: () => updateFilter('rating', '') });
  if (filters.continue_watching) {
    activeFilterChips.push({
      key: 'continue',
      label: 'Continue Watching',
      clear: () => {
        setFilters((prev) => ({
          ...prev,
          continue_watching: false,
          sort_by: prev.sort_by === 'continue_watching' ? 'recent' : prev.sort_by,
        }));
        setVideoPage(1);
      },
    });
  }
  if (filters.duration_min || filters.duration_max) {
    activeFilterChips.push({
      key: 'dur',
      label: `Duration: ${filters.duration_min || '0'}s–${filters.duration_max || '∞'}s`,
      clear: () => {
        setFilters((prev) => ({ ...prev, duration_min: '', duration_max: '' }));
        setVideoPage(1);
      },
    });
  }

  const handleOpenSheetForVideo = async (v: VideoItem) => {
    if (v.has_sheet) {
      try {
        const opened = await openSheetViewerNative(v.id, v.title, profile, epoch);
        if (!opened) setInlineSheet({ videoId: v.id, title: v.title });
      } catch {
        setInlineSheet({ videoId: v.id, title: v.title });
      }
    } else if (v.has_still) {
      setStillPreview({ id: v.id, v: v.updated_at });
    } else {
      handleOpenVideo(v.id);
    }
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (tab !== 'videos' || selectedVideoId !== null) return;
      const target = e.target as HTMLElement | null;
      const isEditable = target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable);
      if (isEditable || playingVideo || inlineSheet || stillPreview || deleteTarget || drawerVideoId !== null) return;
      const pageIds = videos.map((item) => item.id);
      if (pageIds.length === 0) return;
      const current = focusedVideoId && pageIds.includes(focusedVideoId) ? focusedVideoId : pageIds[0];
      const idx = pageIds.indexOf(current);
      const focused = videos.find((item) => item.id === current);
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
        e.preventDefault();
        setFocusedVideoId(pageIds[Math.min(pageIds.length - 1, idx + 1)]);
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
        e.preventDefault();
        setFocusedVideoId(pageIds[Math.max(0, idx - 1)]);
      } else if (e.key === 'Enter' && focused) {
        e.preventDefault();
        setDrawerVideoId(focused.id);
      } else if (e.key === ' ' && focused) {
        e.preventDefault();
        setPlayingVideo(focused);
      } else if ((e.key === 's' || e.key === 'S') && focused) {
        e.preventDefault();
        void handleOpenSheetForVideo(focused);
      } else if (focused && e.key >= '1' && e.key <= '5') {
        const rating = e.key === '1' ? 'Kinda Bad' : e.key === '2' ? 'Decent' : e.key === '3' ? 'Pretty Good' : 'Best';
        void apiRequest(`/api/videos/${focused.id}`, { method: 'PATCH', body: JSON.stringify({ rating }) })
          .then(() => {
            setVideos((prev) => prev.map((item) => item.id === focused.id ? { ...item, rating } : item));
            invalidateProfileCache(profile);
          })
          .catch((err) => pushToast(err?.message || 'Could not save rating', 'err'));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [tab, selectedVideoId, videos, focusedVideoId, playingVideo, inlineSheet, stillPreview, deleteTarget, profile, drawerVideoId]);

  const activeJob = jobs.find((j) => j.status === 'running' || j.status === 'queued') || jobs[0];

  // Group videos by actress when toggle is active
  const groupedSections: Array<{ heading: string | null; items: VideoItem[] }> = [];
  if (filters.group_by_actress) {
    const byAct = new Map<string, VideoItem[]>();
    for (const v of videos) {
      const key = v.primary_actress_name || 'Uncredited';
      const arr = byAct.get(key) || [];
      arr.push(v);
      byAct.set(key, arr);
    }
    byAct.forEach((arr, heading) => groupedSections.push({ heading, items: arr }));
  } else {
    groupedSections.push({ heading: null, items: videos });
  }

  return (
    <div className="app-shell">
      {/* Floating Liquid Glass Sidebar */}
      <aside className="sidebar">
        <div className="brand-header">
          <div className="brand-left">
            <span className="brand-mark" aria-hidden="true">
              <Film size={17} strokeWidth={2.2} />
            </span>
            <span className="brand-title">GFramekeep</span>
          </div>
          <span className="brand-version">{appVersion}</span>
        </div>

        {/* Appearance Switcher (Light Crystal Frost / Dark Obsidian / Auto) */}
        <div className="segmented-glass theme-switcher" role="group" aria-label="Appearance theme" data-testid="theme-mode-switch">
          <button
            type="button"
            className={themeMode === 'light' ? 'is-active' : ''}
            onClick={() => setAndPersistThemeMode('light')}
            title="Light Crystal Frost Glass"
            data-testid="theme-light-btn"
          >
            <Sun size={12} /> Light
          </button>
          <button
            type="button"
            className={themeMode === 'dark' ? 'is-active' : ''}
            onClick={() => setAndPersistThemeMode('dark')}
            title="Dark Midnight Obsidian Glass"
            data-testid="theme-dark-btn"
          >
            <Moon size={12} /> Dark
          </button>
          <button
            type="button"
            className={themeMode === 'system' ? 'is-active' : ''}
            onClick={() => setAndPersistThemeMode('system')}
            title="Follow system appearance"
            data-testid="theme-system-btn"
          >
            <Monitor size={12} /> Auto
          </button>
        </div>

        {/* Profile Selector (Default passwordless vs Super User encrypted) */}
        <div className={`profile-pill ${profile === 'superuser' ? 'superuser' : ''}`} data-testid="profile-indicator">
          <div style={{ display: 'flex', alignItems: 'center', gap: 9, minWidth: 0 }}>
            <span className="profile-avatar" aria-hidden="true">
              {profile === 'superuser' ? <Shield size={14} /> : <Users size={14} />}
            </span>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontSize: 13, fontWeight: 600, lineHeight: 1.2 }}>
                {profile === 'superuser' ? 'Super User' : 'Default'}
              </div>
              <div className="profile-sub">
                {profile === 'superuser' ? 'Encrypted Vault' : 'Local Library'}
              </div>
            </div>
          </div>
          {profile === 'superuser' ? (
            <button
              onClick={handleLockSuperUser}
              disabled={profileSwitching}
              title="Switch back to Default and lock Super User (Ctrl+Shift+L)"
              data-testid="lock-superuser-btn"
            >
              <Lock size={12} /> {profileSwitching ? 'Locking…' : 'Lock'}
            </button>
          ) : (
            <button
              onClick={() => setShowProfileModal(true)}
              disabled={profileSwitching}
              style={{ padding: '4px 10px', fontSize: 12, borderRadius: '999px' }}
              data-testid="open-superuser-btn"
            >
              Switch
            </button>
          )}
        </div>

        <div className="nav-section-label">Library</div>
        <button
          className={`nav-item ${tab === 'videos' && selectedVideoId === null ? 'active' : ''}`}
          onClick={() => { setSelectedVideoId(null); setSelectedActressId(null); setTab('videos'); }}
        >
          <span className="nav-item-left"><Film size={15} /> Videos</span>
          {(tab !== 'videos' || selectedVideoId !== null || showVideos) && <span className="badge">{videoTotal}</span>}
        </button>
        <button
          className={`nav-item ${tab === 'actresses' ? 'active' : ''}`}
          onClick={() => { setSelectedVideoId(null); setSelectedActressId(null); setTab('actresses'); }}
        >
          <span className="nav-item-left"><Users size={15} /> Actresses</span>
        </button>
        <button
          className={`nav-item ${tab === 'folders' ? 'active' : ''}`}
          onClick={() => { setSelectedVideoId(null); setSelectedActressId(null); setTab('folders'); }}
        >
          <span className="nav-item-left"><Folder size={15} /> Folders</span>
          <span className="badge">{sources.length}</span>
        </button>
        <button
          className={`nav-item ${tab === 'duplicates' ? 'active' : ''}`}
          onClick={() => { setSelectedVideoId(null); setSelectedActressId(null); setTab('duplicates'); }}
        >
          <span className="nav-item-left"><Copy size={15} /> Duplicates</span>
        </button>

        {/* Saved Collections */}
        <div className="nav-section-label">Saved Collections</div>
        {collections.length === 0 && (
          <div style={{ fontSize: 12, color: 'var(--text-muted)', padding: '2px 10px 6px' }}>
            No saved filters yet
          </div>
        )}
        {collections.map((c) => (
          <div key={c.id} style={{ display: 'flex', alignItems: 'center' }}>
            <button className="nav-item" style={{ flex: 1 }} onClick={() => handleApplyCollection(c)}>
              <span className="nav-item-left"><Bookmark size={13} /> {c.name}</span>
            </button>
            <button
              className="btn-quiet"
              style={{ padding: 4 }}
              title="Delete saved collection"
              onClick={async () => {
                try {
                  await apiRequest(`/api/collections/${c.id}`, { method: 'DELETE' });
                  loadSideMetadata();
                } catch (err: any) {
                  pushToast(err?.message || 'Could not delete collection', 'err');
                }
              }}
            ><X size={11} /></button>
          </div>
        ))}

        {/* System & Controls — NOTE: Standalone Tagging tab is retired! */}
        <div className="nav-section-label">Controls</div>
        <button
          className={`nav-item ${tab === 'ai' ? 'active' : ''}`}
          onClick={() => { setSelectedVideoId(null); setSelectedActressId(null); setTab('ai'); }}
        >
          <span className="nav-item-left"><Sparkles size={15} /> AI Settings</span>
        </button>
        <button
          className={`nav-item ${tab === 'companion' ? 'active' : ''}`}
          onClick={() => { setSelectedVideoId(null); setSelectedActressId(null); setTab('companion'); }}
        >
          <span className="nav-item-left"><Smartphone size={15} /> Companion Devices</span>
        </button>
        <button
          className={`nav-item ${tab === 'jobs' ? 'active' : ''}`}
          onClick={() => { setSelectedVideoId(null); setSelectedActressId(null); setTab('jobs'); }}
        >
          <span className="nav-item-left"><Activity size={15} /> Job Status</span>
          {jobs.filter((j) => j.status === 'running' || j.status === 'queued').length > 0 && (
            <span className="badge badge-accent">
              {jobs.filter((j) => j.status === 'running' || j.status === 'queued').length}
            </span>
          )}
        </button>

        {/* Compact Job Status Footer */}
        <div className="job-footer">
          {activeJob ? (
            <div
              onClick={() => { setSelectedVideoId(null); setTab('jobs'); }}
              className="job-footer-pod"
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11.5, fontWeight: 600 }}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <span className={`status-dot ${activeJob.status === 'running' ? 'active' : activeJob.status === 'failed' ? 'err' : activeJob.status === 'completed' ? 'online' : ''}`} />
                  {activeJob.job_type.replace(/_/g, ' ')}
                </span>
                <span style={{ color: 'var(--text-muted)', fontSize: 10.5 }}>{activeJob.status}</span>
              </div>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 3, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {activeJob.stage}
              </div>
              {activeJob.status === 'running' && (
                <div className="progress-track" style={{ marginTop: 6 }}>
                  <div className="progress-fill" style={{ width: `${Math.round(activeJob.progress * 100)}%` }} />
                </div>
              )}
            </div>
          ) : (
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11.5, color: 'var(--text-muted)', padding: '2px 8px' }}>
              <span className="status-dot" /> Idle · No background jobs
            </div>
          )}
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="main-pane">
        {selectedVideoId !== null ? (
          <VideoDetailView
            key={`${profile}:${epoch}:${selectedVideoId}`}
            videoId={selectedVideoId}
            profile={profile}
            epoch={epoch}
            refreshToken={refreshToken}
            onBack={handleBack}
            onOpenActress={handleOpenActressFromVideo}
            onOpenSheetInline={(vid, title) => setInlineSheet({ videoId: vid, title })}
            onRequestDelete={setDeleteTarget}
            onMutated={() => {
              invalidateProfileCache(profile);
              setRefreshToken((t) => t + 1);
            }}
          />
        ) : tab === 'videos' ? (
          <>
            {/* Top Search & Contextual Actions Bar */}
            <div className="topbar">
              <div className="search-wrap">
                <Search size={15} className="search-icon" />
                <input
                  ref={searchInputRef}
                  type="search"
                  placeholder="Search filenames, titles, actresses, or aliases… (/)"
                  value={filters.q}
                  onChange={(e) => updateFilter('q', e.target.value)}
                  data-testid="catalogue-search-input"
                />
              </div>

              <button className={showFilters ? 'btn-primary' : ''} onClick={() => setShowFilters((s) => !s)}>
                <SlidersHorizontal size={14} /> Filters
              </button>

              <button
                className={filters.continue_watching ? 'btn-primary' : ''}
                data-testid="continue-watching-toggle"
                title="In-progress videos, most recently played first"
                onClick={() => {
                  setFilters((prev) => {
                    const next = !prev.continue_watching;
                    return {
                      ...prev,
                      continue_watching: next,
                      sort_by: next ? 'continue_watching' : (prev.sort_by === 'continue_watching' ? 'recent' : prev.sort_by),
                    };
                  });
                  setVideoPage(1);
                }}
              >
                <Play size={14} /> Continue Watching
              </button>

              <div className="sort-control" data-testid="sort-control">
              <select
                value={filters.continue_watching ? 'continue_watching' : filters.sort_by}
                onChange={(e) => {
                  const value = e.target.value;
                  if (value === 'continue_watching') {
                    setFilters((prev) => ({ ...prev, continue_watching: true, sort_by: 'continue_watching' }));
                  } else {
                    setFilters((prev) => ({ ...prev, continue_watching: false, sort_by: value }));
                  }
                  setVideoPage(1);
                }}
                aria-label="Sort by"
              >
                <option value="recent">Sort: Recent</option>
                <option value="name">Sort: Name</option>
                <option value="duration">Sort: Duration</option>
                <option value="actress">Sort: Actress</option>
                <option value="rating">Sort: Rating</option>
                <option value="watched_first">Sort: Watched first</option>
                <option value="unwatched_first">Sort: Unwatched first</option>
                <option value="continue_watching">Sort: Continue watching</option>
              </select>

              <button
                onClick={() => updateFilter('sort_dir', filters.sort_dir === 'desc' ? 'asc' : 'desc')}
                title="Toggle sort direction"
                aria-label="Toggle sort direction"
              >
                {filters.sort_dir === 'desc' ? '↓' : '↑'}
              </button>
              </div>

              <button
                className={filters.group_by_actress ? 'btn-primary' : ''}
                onClick={() => updateFilter('group_by_actress', !filters.group_by_actress)}
              >
                <Layers size={14} /> Group by actress
              </button>

              <div className="segmented-glass" role="group" aria-label="Videos layout mode" data-testid="video-view-mode-switch">
                <button
                  className={videoViewMode === 'small' ? 'is-active' : ''}
                  onClick={() => setAndPersistViewMode('small')}
                  title="Small compact grid view"
                >
                  <Grid3x3 size={14} /> Small
                </button>
                <button
                  className={videoViewMode === 'medium' ? 'is-active' : ''}
                  onClick={() => setAndPersistViewMode('medium')}
                  title="Medium balanced grid view"
                >
                  <Grid2x2 size={14} /> Medium
                </button>
                <button
                  className={videoViewMode === 'large' ? 'is-active' : ''}
                  onClick={() => setAndPersistViewMode('large')}
                  title="Large showcase grid view"
                >
                  <Maximize2 size={14} /> Large
                </button>
                <button
                  className={videoViewMode === 'list' ? 'is-active' : ''}
                  onClick={() => setAndPersistViewMode('list')}
                  title="Compact list view"
                >
                  <List size={14} /> List
                </button>
              </div>

              <button onClick={handleSaveCollection}>
                <BookmarkPlus size={14} /> Save collection
              </button>
            </div>

            {/* Expandable Filter & Contextual Batch Bar */}
            {showFilters && (
              <div className="filter-bar">
                <select value={filters.source_id ?? ''} onChange={(e) => updateFilter('source_id', e.target.value ? Number(e.target.value) : null)}>
                  <option value="">All folders</option>
                  {sources.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
                </select>
                <select value={filters.keyword} onChange={(e) => updateFilter('keyword', e.target.value)}>
                  <option value="">All keywords</option>
                  {facets.keywords.map((k) => <option key={k.tag} value={k.tag}>{k.tag} ({k.count})</option>)}
                </select>
                <select value={filters.ext} onChange={(e) => updateFilter('ext', e.target.value)}>
                  <option value="">All formats</option>
                  {facets.formats.map((f) => <option key={f} value={f}>{f.toUpperCase()}</option>)}
                </select>
                <select value={filters.resolution} onChange={(e) => updateFilter('resolution', e.target.value)}>
                  <option value="">All resolutions</option>
                  <option value="4k">4K (2160p+)</option>
                  <option value="1080p">1080p</option>
                  <option value="720p">720p</option>
                  <option value="sd">SD</option>
                </select>
                <select
                  value={filters.uncredited ? '__uncredited__' : filters.actress_id ?? ''}
                  onChange={(e) => {
                    const val = e.target.value;
                    if (val === '__uncredited__') {
                      setFilters((prev) => ({ ...prev, uncredited: true, actress_id: null }));
                    } else if (val === '') {
                      setFilters((prev) => ({ ...prev, uncredited: false, actress_id: null }));
                    } else {
                      setFilters((prev) => ({ ...prev, uncredited: false, actress_id: Number(val) }));
                    }
                    setVideoPage(1);
                  }}
                  aria-label="Filter by actress"
                >
                  <option value="">All actresses</option>
                  <option value="__uncredited__">Uncredited only</option>
                  {(facets.actresses || []).map((af) => (
                    <option key={af.id} value={af.id}>{af.display_name} ({af.video_count})</option>
                  ))}
                </select>
                <select value={filters.watched} onChange={(e) => updateFilter('watched', e.target.value)}>
                  <option value="">All watch states</option>
                  <option value="unwatched">Unwatched</option>
                  <option value="watched">Watched</option>
                </select>
                <select value={filters.rating} onChange={(e) => updateFilter('rating', e.target.value)}>
                  <option value="">All ratings</option>
                  {RATING_OPTIONS.map((r) => <option key={r} value={r}>{r}</option>)}
                  <option value="unrated">Unrated</option>
                </select>
                <input
                  type="number"
                  placeholder="Min sec"
                  value={filters.duration_min}
                  onChange={(e) => updateFilter('duration_min', e.target.value)}
                  style={{ width: 84 }}
                />
                <input
                  type="number"
                  placeholder="Max sec"
                  value={filters.duration_max}
                  onChange={(e) => updateFilter('duration_max', e.target.value)}
                  style={{ width: 84 }}
                />
                <button onClick={() => { setFilters(DEFAULT_FILTERS); setDebouncedQ(''); setVideoPage(1); }}>Reset</button>

                <div style={{ marginLeft: 'auto', display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <button
                    onClick={() =>
                      apiRequest('/api/stills/bulk-generate', { method: 'POST', body: JSON.stringify({}) })
                        .then(() => pushToast('Started bulk screenshot generation'))
                        .catch((err) => pushToast(err?.message || 'Bulk stills failed', 'err'))
                    }
                  >
                    <Image size={13} /> Bulk-generate missing screenshots
                  </button>
                  <button
                    onClick={() =>
                      apiRequest('/api/sheets/bulk-generate', { method: 'POST', body: JSON.stringify({}) })
                        .then(() => pushToast('Started bulk screenshot sheet generation'))
                        .catch((err) => pushToast(err?.message || 'Bulk sheets failed', 'err'))
                    }
                  >
                    <Grid size={13} /> Bulk-generate sheets
                  </button>
                  {facets.pending_tag_count > 0 && (
                    <button className="btn-primary" onClick={handleBulkApplyPending}>
                      <Tag size={13} /> Apply {facets.pending_tag_count} detected keywords
                    </button>
                  )}
                </div>
              </div>
            )}

            {activeFilterChips.length > 0 && (
              <div className="active-chips-bar" data-testid="active-filter-chips">
                <span className="badge" data-testid="filter-result-count">{videoTotal} result{videoTotal === 1 ? '' : 's'}</span>
                {activeFilterChips.map((chip) => (
                  <button key={chip.key} className="badge badge-accent chip-dismiss" onClick={chip.clear}>
                    {chip.label} <X size={11} />
                  </button>
                ))}
                <button
                  className="btn-quiet"
                  style={{ padding: '2px 8px', fontSize: 12 }}
                  onClick={() => { setFilters(DEFAULT_FILTERS); setDebouncedQ(''); setVideoPage(1); }}
                >
                  Clear all
                </button>
              </div>
            )}

            {/* Video Catalogue Grid */}
            <div className="content-scroll" ref={contentScrollRef}>
              {backendConnecting && (
                <div className="panel panel-warn">
                  Starting GFramekeep local backend… connecting to 127.0.0.1:18421
                </div>
              )}
              {bannerNotice && (
                <div className="panel panel-notice" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span>{bannerNotice}</span>
                  <button className="btn-quiet" style={{ padding: 2 }} onClick={() => setBannerNotice('')}><X size={13} /></button>
                </div>
              )}

              {!backendConnecting && (
                <CatalogueStatus state={searchPending ? 'loading' : videoState} list="videos" onRetry={fetchVideos} />
              )}
              {!showVideos ? null : videos.length === 0 ? (
                <div className="panel" style={{ textAlign: 'center', padding: 44 }}>
                  {filters.continue_watching ? (
                    <>
                      <h2 style={{ marginBottom: 8 }}>Nothing to continue</h2>
                      <p style={{ color: 'var(--text-secondary)', marginTop: 0 }}>
                        Play a video in GFramekeep. Anything you leave in progress shows up here, newest first.
                      </p>
                    </>
                  ) : (
                    <>
                      <h2 style={{ marginBottom: 8 }}>No videos match right now</h2>
                      <p style={{ color: 'var(--text-secondary)', marginTop: 0 }}>
                        Add a local folder under <strong>Folders</strong> and run <strong>Scan for new or changed videos</strong>, or adjust your search and filters.
                      </p>
                      <button className="btn-primary" onClick={() => setTab('folders')}>Open Folders</button>
                    </>
                  )}
                </div>
              ) : (
                groupedSections.map((section, idx) => (
                  <div key={section.heading || idx} style={{ marginBottom: 24 }}>
                    {section.heading && <h2 style={{ marginBottom: 12 }}>{section.heading}</h2>}
                    <div
                      className={
                        videoViewMode === 'list'
                          ? 'video-list-view'
                          : `video-grid grid-${videoViewMode}`
                      }
                      data-testid="videos-collection-container"
                    >
                      {section.items.map((v) => (
                        <article
                          key={v.id}
                          className={`${videoViewMode === 'list' ? 'video-list-row' : 'video-card'}${selectedIds.includes(v.id) ? ' is-selected' : ''}${focusedVideoId === v.id ? ' is-focused' : ''}`}
                          data-testid={`video-card-${v.id}`}
                          onMouseEnter={() => setFocusedVideoId(v.id)}
                        >
                          {/* Main Face Thumbnail FIRST + separately clickable Screenshot Sheet / Still BESIDE it in 1 card */}
                          <div className="video-card-media">
                            <label className="video-select-check" onClick={(e) => e.stopPropagation()}>
                              <input
                                type="checkbox"
                                className="checkbox-native"
                                checked={selectedIds.includes(v.id)}
                                aria-label={`Select ${v.title}`}
                                onChange={(e) => {
                                  const pageIds = groupedSections.flatMap((s) => s.items.map((item) => item.id));
                                  if (e.nativeEvent instanceof MouseEvent && (e.nativeEvent as MouseEvent).shiftKey && lastSelectedId != null) {
                                    const a = pageIds.indexOf(lastSelectedId);
                                    const b = pageIds.indexOf(v.id);
                                    if (a >= 0 && b >= 0) {
                                      const [lo, hi] = a < b ? [a, b] : [b, a];
                                      const range = pageIds.slice(lo, hi + 1);
                                      setSelectedIds((prev) => Array.from(new Set([...prev, ...range])));
                                      setLastSelectedId(v.id);
                                      return;
                                    }
                                  }
                                  setSelectedIds((prev) => prev.includes(v.id) ? prev.filter((id) => id !== v.id) : [...prev, v.id]);
                                  setLastSelectedId(v.id);
                                }}
                              />
                            </label>
                            <div className="video-card-thumb-wrap">
                              <VideoHoverThumb video={v} profile={profile} onOpen={() => handleOpenVideo(v.id)} />
                              <span className="media-chip">{formatDuration(v.duration)}</span>
                              {v.watched && <span className="media-chip-watched">Watched</span>}
                              <WatchProgressBar video={v} />
                            </div>

                            <button
                              className="video-card-still-btn"
                              onClick={() => handleOpenSheetForVideo(v)}
                              title={v.has_sheet ? 'Open screenshot sheet' : v.has_still ? 'Open accompanying screenshot' : 'Open video details'}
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

                          <div className="video-card-body">
                            <div className="video-card-hover-actions" data-testid={`video-hover-actions-${v.id}`}>
                              <button type="button" title="Play" onClick={(e) => { e.stopPropagation(); setPlayingVideo(v); }}><Play size={13} /></button>
                              <button type="button" title="Open sheet" onClick={(e) => { e.stopPropagation(); void handleOpenSheetForVideo(v); }}><Grid size={13} /></button>
                              <button
                                type="button"
                                title={v.watched ? 'Mark unwatched' : 'Mark watched'}
                                onClick={async (e) => {
                                  e.stopPropagation();
                                  const nextWatched = !v.watched;
                                  try {
                                    await apiRequest(`/api/videos/${v.id}`, { method: 'PATCH', body: JSON.stringify({ watched: nextWatched }) });
                                    setVideos((prev) => prev.map((item) => item.id === v.id ? { ...item, watched: nextWatched } : item));
                                    invalidateProfileCache(profile);
                                  } catch (err: any) {
                                    pushToast(err?.message || 'Could not update watch status', 'err');
                                  }
                                }}
                              >
                                {v.watched ? <Eye size={13} /> : <EyeOff size={13} />}
                              </button>
                              <button type="button" title="Quick view" onClick={(e) => { e.stopPropagation(); setDrawerVideoId(v.id); }}>View</button>
                              {RATING_OPTIONS.map((rating, idx) => (
                                <button
                                  key={rating}
                                  type="button"
                                  title={`Rate ${rating}`}
                                  onClick={async (e) => {
                                    e.stopPropagation();
                                    try {
                                      await apiRequest(`/api/videos/${v.id}`, { method: 'PATCH', body: JSON.stringify({ rating }) });
                                      setVideos((prev) => prev.map((item) => item.id === v.id ? { ...item, rating } : item));
                                      invalidateProfileCache(profile);
                                    } catch (err: any) {
                                      pushToast(err?.message || 'Could not save rating', 'err');
                                    }
                                  }}
                                >
                                  {idx + 1}
                                </button>
                              ))}
                            </div>
                            <div className="video-card-title" onClick={() => handleOpenVideo(v.id)}>
                              {v.title}
                            </div>
                            <div className="video-card-filename" title={v.path}>
                              {v.filename}
                            </div>
                            <div className="video-card-meta">
                              <span className="badge">{v.res_bucket.toUpperCase()}</span>
                              <span className="badge">{v.ext.toUpperCase()}</span>
                              {v.rating && <span className="badge badge-green">{v.rating}</span>}
                              {v.primary_actress_name && (
                                <button
                                  className="badge"
                                  style={{ cursor: 'pointer' }}
                                  onClick={() => v.primary_actress_id && handleOpenActressFromVideo(v.primary_actress_id)}
                                >
                                  {v.primary_actress_name}
                                </button>
                              )}
                              <button
                                className="btn-quiet"
                                style={{ marginLeft: 'auto', padding: '2px 5px' }}
                                title={v.playback_position_sec && v.playback_position_sec >= 5 ? `Resume at ${formatDuration(v.playback_position_sec)}` : 'Play video'}
                                onClick={() => setPlayingVideo(v)}
                              >
                                <Play size={13} />
                              </button>
                              <button
                                className="btn-quiet"
                                style={{ padding: '2px 5px' }}
                                title={v.watched ? 'Mark unwatched' : 'Mark watched'}
                                onClick={async () => {
                                  const nextWatched = !v.watched;
                                  try {
                                    await apiRequest(`/api/videos/${v.id}`, {
                                      method: 'PATCH',
                                      body: JSON.stringify({ watched: nextWatched }),
                                    });
                                    setVideos((prev) => prev.map((item) => (
                                      item.id === v.id ? { ...item, watched: nextWatched } : item
                                    )));
                                    invalidateProfileCache(profile);
                                  } catch (err: any) {
                                    pushToast(err?.message || 'Could not update watch status', 'err');
                                  }
                                }}
                              >
                                {v.watched ? <Eye size={13} /> : <EyeOff size={13} />}
                              </button>
                            </div>
                          </div>
                        </article>
                      ))}
                    </div>
                  </div>
                ))
              )}

              {showVideos && videos.length > 0 && (
                <div className="selection-toolbar" data-testid="selection-toolbar">
                  <button onClick={() => setSelectedIds(groupedSections.flatMap((s) => s.items.map((item) => item.id)))}>Select all on page</button>
                  <button onClick={() => setSelectedIds([])} disabled={selectedIds.length === 0}>Clear selection</button>
                  <span style={{ color: 'var(--text-muted)', fontSize: 12.5 }}>{selectedIds.length} selected</span>
                </div>
              )}

              {/* Catalogue Pagination Bar */}
              {showVideos && <div className="pagination-bar" data-testid="video-pagination">
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span>Videos per page:</span>
                  <select
                    value={videoPageSize}
                    onChange={(e) => { setVideoPageSize(Number(e.target.value) as PageSize); setVideoPage(1); }}
                  >
                    {PAGE_SIZE_OPTIONS.map((ps) => <option key={ps} value={ps}>{ps}</option>)}
                  </select>
                  <span style={{ color: 'var(--text-muted)', fontSize: 12.5 }}>({videoTotal} total)</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <button disabled={videoPage <= 1} onClick={() => setVideoPage((p) => Math.max(1, p - 1))}>Previous</button>
                  <span data-testid="video-page-indicator">Page {videoPage} of {videoTotalPages}</span>
                  <button disabled={videoPage >= videoTotalPages} onClick={() => setVideoPage((p) => Math.min(videoTotalPages, p + 1))}>Next</button>
                </div>
              </div>}
            </div>
            {drawerVideoId !== null && selectedVideoId === null && (
              <VideoQuickDrawer
                videoId={drawerVideoId}
                profile={profile}
                onClose={() => setDrawerVideoId(null)}
                onExpand={() => { const id = drawerVideoId; setDrawerVideoId(null); if (id) handleOpenVideo(id); }}
                onPlay={() => {
                  const found = videos.find((item) => item.id === drawerVideoId);
                  if (found) setPlayingVideo(found);
                }}
                onMutated={() => { invalidateProfileCache(profile); setRefreshToken((t) => t + 1); }}
              />
            )}
            {selectedIds.length > 0 && (
              <div className="batch-action-bar" data-testid="batch-action-bar">
                <strong>{selectedIds.length} selected</strong>
                <input value={batchTag} onChange={(e) => setBatchTag(e.target.value)} placeholder="Tag" aria-label="Batch tag" />
                <button onClick={async () => {
                  if (!batchTag.trim()) return;
                  await apiRequest('/api/videos/bulk', { method: 'POST', body: JSON.stringify({ video_ids: selectedIds, action: 'add_tags', tags: [batchTag.trim()] }) });
                  setBatchTag('');
                  clearVideoSelection();
                  invalidateProfileCache(profile, true);
                  setRefreshToken((t) => t + 1);
                }}>Add tag</button>
                <button onClick={async () => {
                  if (!batchTag.trim()) return;
                  await apiRequest('/api/videos/bulk', { method: 'POST', body: JSON.stringify({ video_ids: selectedIds, action: 'remove_tags', tags: [batchTag.trim()] }) });
                  clearVideoSelection();
                  invalidateProfileCache(profile, true);
                  setRefreshToken((t) => t + 1);
                }}>Remove tag</button>
                <select value={batchActressId} onChange={(e) => setBatchActressId(e.target.value)} aria-label="Assign actress">
                  <option value="">Assign actress</option>
                  {(facets.actresses || []).map((af) => <option key={af.id} value={af.id}>{af.display_name}</option>)}
                </select>
                <button disabled={!batchActressId} onClick={async () => {
                  await apiRequest('/api/videos/bulk', { method: 'POST', body: JSON.stringify({ video_ids: selectedIds, action: 'assign_actress', actress_id: Number(batchActressId) }) });
                  clearVideoSelection();
                  invalidateProfileCache(profile, true);
                  setRefreshToken((t) => t + 1);
                }}>Assign</button>
                <button onClick={async () => {
                  await apiRequest('/api/videos/bulk', { method: 'POST', body: JSON.stringify({ video_ids: selectedIds, action: 'mark_watched' }) });
                  clearVideoSelection();
                  invalidateProfileCache(profile, true);
                  setRefreshToken((t) => t + 1);
                }}>Mark watched</button>
                <button onClick={async () => {
                  await apiRequest('/api/videos/bulk', { method: 'POST', body: JSON.stringify({ video_ids: selectedIds, action: 'mark_unwatched' }) });
                  clearVideoSelection();
                  invalidateProfileCache(profile, true);
                  setRefreshToken((t) => t + 1);
                }}>Mark unwatched</button>
                <button onClick={async () => {
                  await apiRequest('/api/videos/bulk', { method: 'POST', body: JSON.stringify({ video_ids: selectedIds, action: 'refresh_thumbnails' }) });
                  clearVideoSelection();
                  pushToast('Started thumbnail refresh for the selection');
                }}>Refresh thumbnails</button>
                <button className="btn-danger" onClick={() => {
                  const chosen = videos.filter((item) => selectedIds.includes(item.id));
                  setDeleteTarget({
                    kind: 'video',
                    videoId: selectedIds[0],
                    videoIds: selectedIds,
                    title: chosen.length === 1 ? chosen[0].title : `${selectedIds.length} selected videos`,
                    pcPath: chosen.length === 1 ? chosen[0].path : `${selectedIds.length} catalogue entries`,
                  });
                }}>Delete</button>
              </div>
            )}
          </>
        ) : tab === 'folders' ? (
          <FoldersView
            key={`${profile}:${epoch}`}
            profile={profile}
            epoch={epoch}
            sources={sources}
            onSourcesChanged={() => {
              invalidateProfileCache(profile, true);
              setRefreshToken((t) => t + 1);
            }}
            onRequestDelete={setDeleteTarget}
          />
        ) : tab === 'actresses' ? (
          <ActressesView
            key={`${profile}:${epoch}`}
            profile={profile}
            epoch={epoch}
            sources={sources}
            refreshToken={refreshToken}
            page={actressPage}
            pageSize={actressPageSize}
            favoritesOnly={actressFavOnly}
            searchQuery={actressSearch}
            onPageChange={setActressPage}
            onPageSizeChange={setActressPageSize}
            onFavoritesOnlyChange={setActressFavOnly}
            onSearchQueryChange={setActressSearch}
            selectedActressId={selectedActressId}
            onSelectActress={handleOpenActressFromGallery}
            onOpenVideo={handleOpenVideo}
          />
        ) : tab === 'duplicates' ? (
          <DuplicatesView
            key={`${profile}:${epoch}`}
            profile={profile}
            epoch={epoch}
            refreshToken={refreshToken}
            onOpenVideo={handleOpenVideo}
            onRequestDelete={setDeleteTarget}
          />
        ) : tab === 'ai' ? (
          <AISettingsView
            key={`${profile}:${epoch}`}
            profile={profile}
            epoch={epoch}
            sources={sources}
            downloadUpdates={downloadUpdates}
          />
        ) : tab === 'companion' ? (
          <CompanionView />
        ) : (
          <JobStatusView
            key={`${profile}:${epoch}`}
            profile={profile}
            jobs={jobs}
            onRefresh={() => loadSideMetadata()}
          />
        )}
      </main>

      {/* Modals & Overlays */}
      {showProfileModal && (
        <ProfileSwitchModal
          state={profileState}
          onClose={() => setShowProfileModal(false)}
          onSwitched={applySwitchedProfile}
        />
      )}

      {legacyInfo?.detected && (
        <LegacyMigrationModal
          legacy={legacyInfo}
          onDismiss={() => setLegacyInfo(null)}
          onMigrated={() => {
            setLegacyInfo(null);
            clearAllClientCaches();
            hydrateHealth().catch(() => {});
            setRefreshToken((t) => t + 1);
          }}
        />
      )}

      {deleteTarget && (
        <DeleteConfirmModal
          target={deleteTarget}
          onClose={() => setDeleteTarget(null)}
          onDeleted={() => {
            invalidateProfileCache(profile, true);
            if (deleteTarget.kind === 'folder' && deleteTarget.sourceId != null && filters.source_id === deleteTarget.sourceId) {
              setFilters((prev) => ({ ...prev, source_id: null }));
              setVideoPage(1);
            }
            if (selectedVideoId !== null) {
              handleBack();
            }
            setRefreshToken((t) => t + 1);
          }}
        />
      )}

      {inlineSheet && (
        <div className="modal-backdrop" style={{ padding: 0 }}>
          <SheetViewerWindow
            videoId={inlineSheet.videoId}
            title={inlineSheet.title}
            profile={profile}
            epoch={epoch}
            onClose={() => setInlineSheet(null)}
          />
        </div>
      )}

      {showSaveCollectionModal && (
        <SaveCollectionModal
          filters={filters}
          onClose={() => setShowSaveCollectionModal(false)}
          onSaved={(name) => {
            loadSideMetadata();
            pushToast(`Saved collection "${name}"`);
          }}
        />
      )}

      {stillPreview !== null && (
        <div className="modal-backdrop" onClick={() => setStillPreview(null)}>
          <div
            style={{ maxWidth: '94vw', maxHeight: '94vh', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 10 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, padding: '6px 12px', borderRadius: 999, background: 'rgba(28, 28, 30, 0.82)', color: '#f5f5f7', backdropFilter: 'blur(16px)' }}>
              <span style={{ fontSize: 12.5 }}>Accompanying screenshot</span>
              <button type="button" onClick={() => setStillPreview(null)} style={{ padding: '4px 10px', fontSize: 12 }}>
                <X size={13} /> Close
              </button>
            </div>
            <img
              src={stillImageUrl(stillPreview.id, stillPreview.v)}
              alt="Accompanying screenshot"
              style={{ maxWidth: '90vw', maxHeight: '84vh', borderRadius: 8 }}
            />
          </div>
        </div>
      )}

      {playingVideo && (
        <VideoPlayerModal
          video={playingVideo}
          onClose={() => {
            setPlayingVideo(null);
            invalidateProfileCache(profile);
            setRefreshToken((t) => t + 1);
          }}
        />
      )}

      {toasts.length > 0 && (
        <div className="toast-stack" aria-live="polite">
          {toasts.map((t) => (
            <div key={t.id} className={`toast-item ${t.tone === 'err' ? 'toast-err' : ''}`}>
              <span>{t.text}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

export default App;
