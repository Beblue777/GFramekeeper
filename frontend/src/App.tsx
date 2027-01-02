import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'motion/react';
import {
  Activity, CheckSquare, PanelRight, Star, Bookmark, BookmarkPlus, Copy, Eye, EyeOff, Film, Folder, Grid, Grid2x2, Grid3x3, Image,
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
import { flushActivePlayback, VideoPlayerModal } from './components/VideoPlayerModal';
import { WatchProgressBar } from './components/WatchProgressBar';
import { VideoHoverThumb, clearScrubCache } from './components/VideoHoverThumb';
import { VideoQuickDrawer } from './components/VideoQuickDrawer';
import { ActressesView } from './components/ActressesView';
import { AISettingsView } from './components/AISettingsView';
import { DuplicatesView } from './components/DuplicatesView';
import { CompanionView } from './components/CompanionView';
import { FoldersView } from './components/FoldersView';
import {
  DeleteConfirmModal, LegacyMigrationModal, ProfileSwitchModal, SaveCollectionModal, type DeleteTarget,
} from './components/Modals';
import { AnimatedNumber } from './components/AnimatedNumber';
import { ModalFrame } from './components/ModalFrame';
import { PaneStage } from './components/PaneStage';
import { ProgressFill } from './components/ProgressFill';
import { SegmentedGlass } from './components/SegmentedGlass';
import { EASE_OUT, MOTION } from './motion';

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
  const [libraryVideoTotal, setLibraryVideoTotal] = useState<number | null>(null);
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
  const focusedVideoIdRef = useRef<number | null>(null);
  focusedVideoIdRef.current = focusedVideoId;
  const hoveredVideoIdRef = useRef<number | null>(null);
  const [drawerVideoId, setDrawerVideoId] = useState<number | null>(null);
  const [batchTag, setBatchTag] = useState('');
  const [batchActressId, setBatchActressId] = useState('');
  const [batchRating, setBatchRating] = useState('');
  const [bulkBusy, setBulkBusy] = useState(false);
  const [showSaveCollectionModal, setShowSaveCollectionModal] = useState(false);

  // Shared collections, sources, jobs, downloads, toasts
  const [appVersion, setAppVersion] = useState('1.0.9');
  const [profileSwitching, setProfileSwitching] = useState(false);
  const [backendReady, setBackendReady] = useState(false);
  const [sseConnected, setSseConnected] = useState(false);
  const [themeMode, setThemeMode] = useState<'light' | 'dark' | 'system'>(() => {
    try {
      const saved = typeof window !== 'undefined' ? window.localStorage.getItem('vh_theme_mode') : null;
      if (saved === 'light' || saved === 'dark' || saved === 'system') return saved;
      return 'light';
    } catch {
      return 'light';
    }
  });
  const setAndPersistThemeMode = (mode: 'light' | 'dark' | 'system') => {
    setThemeMode(mode);
    try { window.localStorage.setItem('vh_theme_mode', mode); } catch { /* ignore */ }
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
      const saved = typeof window !== 'undefined' ? window.localStorage.getItem('vh_video_view_mode') : null;
      if (saved === 'small' || saved === 'medium' || saved === 'large' || saved === 'list') return saved;
      return 'medium';
    } catch {
      return 'medium';
    }
  });
  const setAndPersistViewMode = (mode: 'small' | 'medium' | 'large' | 'list') => {
    setVideoViewMode(mode);
    try { window.localStorage.setItem('vh_video_view_mode', mode); } catch { /* ignore */ }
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
  const sidebarRef = useRef<HTMLElement | null>(null);
  const reduceMotion = useReducedMotion();

  const pushToast = useCallback((text: string, tone: 'ok' | 'err' = 'ok') => {
    const id = ++toastSeqRef.current;
    setToasts((prev) => [...prev.slice(-3), { id, text, tone }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3600);
  }, []);

  // Refs for stale-response prevention, prefetching & scroll restoration
  const videoSeqRef = useRef(0);
  // Saved rating/watched edits that a list response requested earlier may not include yet.
  const videoPatchSeqRef = useRef(0);
  const savedVideoPatchesRef = useRef<Map<number, { seq: number; patch: Partial<VideoItem> }>>(new Map());
  const videoPatchInFlightRef = useRef<Set<string>>(new Set());
  const profileRef = useRef(profileState.profile);
  const epochRef = useRef(profileState.epoch);
  profileRef.current = profileState.profile;
  epochRef.current = profileState.epoch;
  const videoAbortRef = useRef<AbortController | null>(null);
  const videoPrefetchTimerRef = useRef<number | null>(null);
  const sideMetaSeqRef = useRef(0);
  const lastFacetKeyRef = useRef('');
  const lastTotalSyncKeyRef = useRef('');
  const facetsPopulatedRef = useRef(false);
  const navStackRef = useRef<NavSnapshot[]>([]);
  const contentScrollRef = useRef<HTMLDivElement | null>(null);
  const pendingScrollYRef = useRef<number | null>(null);

  const profile = profileState.profile;
  const epoch = profileState.epoch;

  // Debounce live search query & duration inputs to prevent request floods while typing
  const [debouncedQ, setDebouncedQ] = useState(filters.q);
  const [debouncedDurMin, setDebouncedDurMin] = useState(filters.duration_min);
  const [debouncedDurMax, setDebouncedDurMax] = useState(filters.duration_max);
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
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedDurMin(filters.duration_min);
      setDebouncedDurMax(filters.duration_max);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [filters.duration_min, filters.duration_max]);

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
    const syncKey = `${profile}:${epoch}:${refreshToken}`;
    if (libraryVideoTotal !== null && lastTotalSyncKeyRef.current === syncKey) return;
    let cancelled = false;
    apiRequest<{ total: number }>('/api/videos?page=1&page_size=24&include_facets=false')
      .then((res) => {
        if (!cancelled && typeof res?.total === 'number') {
          setLibraryVideoTotal(res.total);
          lastTotalSyncKeyRef.current = syncKey;
        }
      })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [backendReady, profile, epoch, refreshToken, tab, selectedVideoId, libraryVideoTotal]);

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
    if (debouncedDurMin) params.set('duration_min', debouncedDurMin);
    if (debouncedDurMax) params.set('duration_max', debouncedDurMax);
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
    debouncedDurMin,
    debouncedDurMax,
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
    const patchSeqAtStart = videoPatchSeqRef.current;
    const withSavedPatches = (items: VideoItem[]) => items.map((item) => {
      const saved = savedVideoPatchesRef.current.get(item.id);
      return saved ? { ...item, ...saved.patch } : item;
    });
    // This response was requested after these edits were saved, so it already has them.
    const dropConfirmedPatches = () => {
      for (const [id, saved] of savedVideoPatchesRef.current) {
        if (saved.seq <= patchSeqAtStart) savedVideoPatchesRef.current.delete(id);
      }
    };

    const isUnfiltered = (
      !debouncedQ.trim()
      && filters.source_id === null
      && !filters.keyword
      && !filters.ext
      && !debouncedDurMin
      && !debouncedDurMax
      && !filters.resolution
      && !filters.uncredited
      && filters.actress_id === null
      && !filters.watched
      && !filters.rating
      && !filters.continue_watching
    );
    const facetKey = JSON.stringify([profile, epoch, refreshToken, debouncedQ, filters.source_id, filters.keyword, filters.ext, debouncedDurMin, debouncedDurMax, filters.resolution, filters.actress_id, filters.uncredited, filters.watched, filters.rating, filters.continue_watching]);
    const includeFacets = videoPage === 1 || !facetsPopulatedRef.current || lastFacetKeyRef.current !== facetKey;
    const reqPath = buildVideosPath(videoPage, includeFacets);
    const cached = getCachedPage<VideoPage>(profile, epoch, reqPath)
      ?? (includeFacets && videoPage > 1 ? getCachedPage<VideoPage>(profile, epoch, buildVideosPath(videoPage, false)) : undefined);
    setVideoState(cached ? 'ready' : 'loading');
    if (cached) {
      setVideos(withSavedPatches(cached.data.items || []));
      setVideoTotal(cached.data.total || 0);
      if (isUnfiltered) {
        setLibraryVideoTotal(cached.data.total || 0);
      }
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
      if (isUnfiltered) {
        setLibraryVideoTotal(res.total || 0);
        lastTotalSyncKeyRef.current = `${profile}:${epoch}:${refreshToken}`;
      }
      dropConfirmedPatches();
      if (!result.notModified) {
        setVideos(withSavedPatches(res.items || []));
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
      pendingScrollYRef.current = null;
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

  const clearFilters = () => {
    setFilters(({ sort_by, sort_dir, group_by_actress }) => ({
      ...DEFAULT_FILTERS, sort_by: sort_by === 'continue_watching' ? 'recent' : sort_by, sort_dir, group_by_actress,
    }));
    setDebouncedQ('');
    setDebouncedDurMin('');
    setDebouncedDurMax('');
    setVideoPage(1);
  };

  const updateFilter = <K extends keyof CatalogueFilterState>(key: K, value: CatalogueFilterState[K]) => {
    setFilters((prev) => ({ ...prev, [key]: value }));
    if (key === 'q' && !String(value)) setDebouncedQ('');
    setVideoPage(1);
    clearVideoSelection();
  };

  useEffect(() => {
    clearVideoSelection();
    setDrawerVideoId(null);
    setFocusedVideoId(null);
    hoveredVideoIdRef.current = null;
    if (contentScrollRef.current && pendingScrollYRef.current === null) contentScrollRef.current.scrollTop = 0;
  }, [debouncedQ, filters, videoPage, videoPageSize]);

  // Profile switching with strict isolation & immediate stale-state clearing
  const applySwitchedProfile = (next: ProfileState) => {
    videoAbortRef.current?.abort();
    videoSeqRef.current += 1;
    videoPatchInFlightRef.current.clear();
    savedVideoPatchesRef.current.clear();
    if (videoPrefetchTimerRef.current) {
      window.clearTimeout(videoPrefetchTimerRef.current);
      videoPrefetchTimerRef.current = null;
    }
    clearAllClientCaches();
    clearScrubCache();
    lastFacetKeyRef.current = '';
    sideMetaSeqRef.current += 1;
    closeAllSheetWindowsNative();
    setInlineSheet(null);
    setStillPreview(null);
    setDeleteTarget(null);
    setPlayingVideo(null);
    setBatchTag('');
    setBatchActressId('');
    setBatchRating('');
    pendingScrollYRef.current = null;
    setShowSaveCollectionModal(false);
    setBannerNotice('');
    setClientSession(next.profile, next.epoch);
    setProfileState(next);
    setVideoState('loading');
    setVideos([]);
    setVideoTotal(0);
    setLibraryVideoTotal(null);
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
    setDebouncedDurMin('');
    setDebouncedDurMax('');
    setRefreshToken((t) => t + 1);
  };

  const handleSwitchToDefault = async () => {
    if (profileSwitching) return;
    setProfileSwitching(true);
    try {
      await flushActivePlayback();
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
      await flushActivePlayback();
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
    setDebouncedDurMin(last.filters.duration_min);
    setDebouncedDurMax(last.filters.duration_max);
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
        else if (isEditable) return;
        else if (drawerVideoId !== null) setDrawerVideoId(null);
        else if (selectedIds.length > 0) clearVideoSelection();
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
    navStackRef.current = [];
    setNavStack([]);
    setSelectedVideoId(null);
    setSelectedActressId(null);
    setTab('videos');
    const nextFilters = { ...DEFAULT_FILTERS, ...col.filters };
    if (nextFilters.sort_by === 'continue_watching') {
      nextFilters.continue_watching = true;
      nextFilters.sort_by = 'recent';
    }
    setFilters(nextFilters);
    setDebouncedQ(nextFilters.q);
    setDebouncedDurMin(nextFilters.duration_min);
    setDebouncedDurMax(nextFilters.duration_max);
    setVideoPage(1);
  };

  const handleBulkApplyPending = async () => {
    if (bulkBusy) return;
    setBulkBusy(true);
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
    } finally {
      setBulkBusy(false);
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
        setDebouncedDurMin('');
        setDebouncedDurMax('');
        setVideoPage(1);
      },
    });
  }

  const handleOpenSheetForVideo = async (v: VideoItem) => {
    const sheetProfile = profile;
    const sheetEpoch = epoch;
    if (v.has_sheet) {
      try {
        const opened = await openSheetViewerNative(v.id, v.title, profile, epoch);
        if (sheetProfile !== profileRef.current || sheetEpoch !== epochRef.current) return;
        if (!opened) setInlineSheet({ videoId: v.id, title: v.title });
      } catch {
        if (sheetProfile !== profileRef.current || sheetEpoch !== epochRef.current) return;
        setInlineSheet({ videoId: v.id, title: v.title });
      }
    } else if (v.has_still) {
      setStillPreview({ id: v.id, v: v.updated_at });
    } else {
      handleOpenVideo(v.id);
    }
  };

  const advancedCount = activeFilterChips.filter(({ key }) => !['q', 'watch', 'continue'].includes(key)).length;

  const groupedSections = useMemo(() => {
    const out: Array<{ heading: string | null; items: VideoItem[] }> = [];
    if (filters.group_by_actress) {
      const byAct = new Map<string, VideoItem[]>();
      for (const v of videos) {
        const key = v.primary_actress_id == null ? v.primary_actress_name || 'Uncredited' : String(v.primary_actress_id);
        const arr = byAct.get(key) || [];
        arr.push(v);
        byAct.set(key, arr);
      }
      byAct.forEach((arr) => out.push({ heading: arr[0].primary_actress_name || 'Uncredited', items: arr }));
    } else {
      out.push({ heading: null, items: videos });
    }
    return out;
  }, [filters.group_by_actress, videos]);

  // A filtered refresh can remove rows without changing the page or the filter itself.
  useEffect(() => {
    const visible = new Set(videos.map((item) => item.id));
    setSelectedIds((prev) => prev.every((id) => visible.has(id)) ? prev : prev.filter((id) => visible.has(id)));
    setLastSelectedId((id) => id != null && visible.has(id) ? id : null);
  }, [videos]);

  const updateVideo = useCallback(async (id: number, patch: Pick<VideoItem, 'rating'> | Pick<VideoItem, 'watched'>) => {
    const lockKey = `${profile}:${epoch}:${id}`;
    if (videoPatchInFlightRef.current.has(lockKey)) return;
    videoPatchInFlightRef.current.add(lockKey);
    const seq = videoSeqRef.current;
    const reqProfile = profile;
    const reqEpoch = epoch;
    try {
      await apiRequest(`/api/videos/${id}`, { method: 'PATCH', body: JSON.stringify(patch) });
      if (profileRef.current !== reqProfile || epochRef.current !== reqEpoch) return;
      invalidateProfileCache(profile);
      savedVideoPatchesRef.current.set(id, {
        seq: ++videoPatchSeqRef.current,
        patch: { ...savedVideoPatchesRef.current.get(id)?.patch, ...patch },
      });
      if (seq !== videoSeqRef.current) {
        setRefreshToken((t) => t + 1);
        return;
      }
      setVideos((prev) => prev.map((item) => item.id === id ? { ...item, ...patch } : item));
      const affectsResults = 'rating' in patch
        ? filters.rating || filters.sort_by === 'rating'
        : filters.watched || ['watched_first', 'unwatched_first'].includes(filters.sort_by) || filters.continue_watching;
      if (affectsResults) {
        setRefreshToken((t) => t + 1);
      }
    } catch (err: any) {
      if (profileRef.current !== reqProfile || epochRef.current !== reqEpoch) return;
      pushToast(err?.message || 'Could not update video', 'err');
    } finally {
      videoPatchInFlightRef.current.delete(lockKey);
    }
  }, [profile, epoch, filters, pushToast]);

  const groupedSectionsRef = useRef(groupedSections);
  groupedSectionsRef.current = groupedSections;

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      // Holding an arrow keeps moving; other shortcuts fire once per press.
      if (e.repeat && !e.key.startsWith('Arrow')) return;
      if (tab !== 'videos' || selectedVideoId !== null || !showVideos || e.altKey) return;
      const selectPage = (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'a';
      if ((e.ctrlKey || e.metaKey) && !selectPage) return;
      const target = e.target as HTMLElement | null;
      const isEditable = target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable);
      if (
        isEditable
        || playingVideo
        || inlineSheet
        || stillPreview
        || deleteTarget
        || drawerVideoId !== null
        || showSaveCollectionModal
        || showProfileModal
        || legacyInfo?.detected
      ) return;
      const isInteractive = Boolean(target && typeof target.closest === 'function' && target.closest('button, a, [role="button"], [tabindex]'));
      if (isInteractive && (e.key === 'Enter' || e.key === ' ')) return;
      const pageItems = filters.group_by_actress
        ? groupedSectionsRef.current.flatMap((s) => s.items)
        : videos;
      const pageIds = pageItems.map((item) => item.id);
      if (pageIds.length === 0) return;
      if (selectPage) {
        e.preventDefault();
        setSelectedIds(pageIds);
        setLastSelectedId(null);
        return;
      }
      const anchorId = focusedVideoIdRef.current ?? hoveredVideoIdRef.current;
      const current = anchorId && pageIds.includes(anchorId) ? anchorId : pageIds[0];
      const idx = pageIds.indexOf(current);
      const focused = pageItems.find((item) => item.id === current);

      const getGridCols = (): number => {
        if (videoViewMode === 'list') return 1;
        const container = document.querySelector('[data-testid="videos-collection-container"]') as HTMLElement | null;
        if (!container) return 1;
        const cols = window.getComputedStyle(container).gridTemplateColumns;
        if (!cols || cols === 'none') return 1;
        return Math.max(1, cols.trim().split(/\s+/).length);
      };
      const focusAndScroll = (nextId: number) => {
        setFocusedVideoId(nextId);
        requestAnimationFrame(() => {
          const el = document.querySelector(`[data-testid="video-card-${nextId}"]`) as HTMLElement | null;
          el?.scrollIntoView({ block: 'nearest' });
        });
      };

      if (e.key === 'ArrowRight') {
        e.preventDefault();
        focusAndScroll(pageIds[Math.min(pageIds.length - 1, idx + 1)]);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        focusAndScroll(pageIds[Math.max(0, idx - 1)]);
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        focusAndScroll(pageIds[Math.min(pageIds.length - 1, idx + getGridCols())]);
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        focusAndScroll(pageIds[Math.max(0, idx - getGridCols())]);
      } else if (e.key === 'Enter' && focused) {
        e.preventDefault();
        setDrawerVideoId(focused.id);
      } else if (e.key === ' ' && focused) {
        e.preventDefault();
        setPlayingVideo(focused);
      } else if ((e.key === 's' || e.key === 'S') && focused) {
        e.preventDefault();
        void handleOpenSheetForVideo(focused);
      } else if (focused && e.key >= '1' && e.key <= '4') {
        // Align 1-4 directly with RATING_OPTIONS (1=Best, 2=Pretty Good, 3=Decent, 4=Kinda Bad).
        const rating = RATING_OPTIONS[Number(e.key) - 1];
        void updateVideo(focused.id, { rating });
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [tab, selectedVideoId, videos, filters.group_by_actress, playingVideo, inlineSheet, stillPreview, deleteTarget, showSaveCollectionModal, showProfileModal, legacyInfo?.detected, profile, epoch, drawerVideoId, videoViewMode, showVideos, updateVideo]);

  const activeJob = jobs.find((j) => j.status === 'running' || j.status === 'queued') || jobs[0];

  return (
    <div className="app-shell">
      {/* Floating Liquid Glass Sidebar */}
      <aside
        className="sidebar"
        ref={sidebarRef}
        onMouseMove={(e) => {
          const node = sidebarRef.current;
          if (!node) return;
          const box = node.getBoundingClientRect();
          node.style.setProperty('--glass-x', `${((e.clientX - box.left) / box.width) * 100}%`);
          node.style.setProperty('--glass-y', `${((e.clientY - box.top) / box.height) * 100}%`);
        }}
      >
        <div className="brand-header">
          <div className="brand-left">
            <span className="brand-mark" aria-hidden="true">
              <Film size={17} strokeWidth={2.2} />
            </span>
            <span className="brand-title">vHotpot</span>
          </div>
          <span className="brand-version">{appVersion}</span>
        </div>

        {/* Appearance Switcher (Light Crystal Frost / Dark Obsidian / Auto) */}
        <SegmentedGlass className="theme-switcher" role="group" aria-label="Appearance theme" data-testid="theme-mode-switch">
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
        </SegmentedGlass>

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
          onClick={() => { navStackRef.current = []; setNavStack([]); setSelectedVideoId(null); setSelectedActressId(null); setTab('videos'); }}
        >
          <span className="nav-item-left"><Film size={15} /> Videos</span>
          {(libraryVideoTotal !== null || showVideos) && (
            <span className="badge"><AnimatedNumber value={libraryVideoTotal ?? videoTotal} /></span>
          )}
        </button>
        <button
          className={`nav-item ${tab === 'actresses' ? 'active' : ''}`}
          onClick={() => { navStackRef.current = []; setNavStack([]); setSelectedVideoId(null); setSelectedActressId(null); setTab('actresses'); }}
        >
          <span className="nav-item-left"><Users size={15} /> Actresses</span>
        </button>
        <button
          className={`nav-item ${tab === 'folders' ? 'active' : ''}`}
          onClick={() => { navStackRef.current = []; setNavStack([]); setSelectedVideoId(null); setSelectedActressId(null); setTab('folders'); }}
        >
          <span className="nav-item-left"><Folder size={15} /> Folders</span>
          <span className="badge"><AnimatedNumber value={sources.length} /></span>
        </button>
        <button
          className={`nav-item ${tab === 'duplicates' ? 'active' : ''}`}
          onClick={() => { navStackRef.current = []; setNavStack([]); setSelectedVideoId(null); setSelectedActressId(null); setTab('duplicates'); }}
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
                  pushToast(`Deleted collection "${c.name}"`);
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
          onClick={() => { navStackRef.current = []; setNavStack([]); setSelectedVideoId(null); setSelectedActressId(null); setTab('ai'); }}
        >
          <span className="nav-item-left"><Sparkles size={15} /> AI Settings</span>
        </button>
        <button
          className={`nav-item ${tab === 'companion' ? 'active' : ''}`}
          onClick={() => { navStackRef.current = []; setNavStack([]); setSelectedVideoId(null); setSelectedActressId(null); setTab('companion'); }}
        >
          <span className="nav-item-left"><Smartphone size={15} /> Companion Devices</span>
        </button>
        <button
          className={`nav-item ${tab === 'jobs' ? 'active' : ''}`}
          onClick={() => { navStackRef.current = []; setNavStack([]); setSelectedVideoId(null); setSelectedActressId(null); setTab('jobs'); }}
        >
          <span className="nav-item-left"><Activity size={15} /> Job Status</span>
          {jobs.filter((j) => j.status === 'running' || j.status === 'queued').length > 0 && (
            <span className="badge badge-accent">
              <AnimatedNumber value={jobs.filter((j) => j.status === 'running' || j.status === 'queued').length} />
            </span>
          )}
        </button>

        {/* Compact Job Status Footer */}
        <div className="job-footer">
          {activeJob ? (
            <div
              onClick={() => { navStackRef.current = []; setNavStack([]); setSelectedVideoId(null); setSelectedActressId(null); setTab('jobs'); }}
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
                  <ProgressFill value={Math.round(activeJob.progress * 100)} />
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
        <PaneStage stageKey={selectedVideoId !== null ? 'detail' : tab}>
        {selectedVideoId !== null ? (() => {
          const curIdx = videos.findIndex((item) => item.id === selectedVideoId);
          const prevVidId = curIdx > 0 ? videos[curIdx - 1].id : null;
          const nextVidId = curIdx >= 0 && curIdx < videos.length - 1 ? videos[curIdx + 1].id : null;
          const posLabel = curIdx >= 0 ? `${curIdx + 1} / ${videos.length}` : undefined;
          return (
            <VideoDetailView
              key={`${profile}:${epoch}`}
              videoId={selectedVideoId}
              profile={profile}
              epoch={epoch}
              refreshToken={refreshToken}
              prevVideoId={prevVidId}
              nextVideoId={nextVidId}
              positionLabel={posLabel}
              onNavigateVideo={(id) => setSelectedVideoId(id)}
              onBack={handleBack}
              onOpenActress={handleOpenActressFromVideo}
              onOpenSheetInline={(vid, title) => setInlineSheet({ videoId: vid, title })}
              onRequestDelete={setDeleteTarget}
              onMutated={() => {
                invalidateProfileCache(profile);
                setRefreshToken((t) => t + 1);
              }}
            />
          );
        })() : tab === 'videos' ? (
          <>
            <header className="topbar videos-header">
              <span className="badge" data-testid="filter-result-count">
                <AnimatedNumber value={videoTotal} /> {activeFilterChips.length > 0 ? `result${videoTotal === 1 ? '' : 's'}` : `video${videoTotal === 1 ? '' : 's'}`}
              </span>

              <div className="search-wrap">
                <Search size={15} className="search-icon" />
                <input
                  ref={searchInputRef}
                  type="search"
                  aria-label="Search videos" placeholder="Search titles, filenames, actresses or aliases… (/)"
                  value={filters.q}
                  onChange={(e) => updateFilter('q', e.target.value)}
                  data-testid="catalogue-search-input"
                />
              </div>

              <button
                className={showFilters ? 'btn-primary' : ''}
                aria-expanded={showFilters}
                onClick={() => setShowFilters((s) => !s)}
              >
                <SlidersHorizontal size={14} /> Filters
                {advancedCount > 0 && !showFilters && <span className="badge badge-accent"><AnimatedNumber value={advancedCount} /></span>}
              </button>

              <button onClick={handleSaveCollection} aria-label="Save collection" title="Save collection">
                <BookmarkPlus size={14} /> <span className="video-wide-label">Save collection</span>
              </button>
              <div className="catalogue-utility-bar">
                <SegmentedGlass role="group" aria-label="Watch status">
                  {['', 'unwatched', 'watched'].map((status) => (
                    <button key={status} aria-pressed={filters.watched === status}
                      className={filters.watched === status ? 'is-active' : ''}
                      onClick={() => updateFilter('watched', status)}>
                      {status === '' ? 'All' : status === 'watched' ? 'Watched' : 'Unwatched'}
                    </button>
                  ))}
                </SegmentedGlass>
                <button
                  className={filters.continue_watching ? 'btn-primary' : ''}
                  aria-pressed={filters.continue_watching}
                  data-testid="continue-watching-toggle"
                  aria-label="Continue Watching" title="Continue Watching"
                  onClick={() => {
                    setFilters((prev) => ({
                      ...prev, continue_watching: !prev.continue_watching,
                      sort_by: prev.sort_by === 'continue_watching' ? 'recent' : prev.sort_by,
                    }));
                    setVideoPage(1);
                  }}
                >
                  <Play size={14} /> <span>Continue<span className="video-wide-label"> Watching</span></span>
                </button>

                <div className="sort-control" data-testid="sort-control">
                  <select
                    value={filters.continue_watching ? 'continue_watching' : filters.sort_by}
                    onChange={(e) => {
                      const value = e.target.value;
                      if (value === 'continue_watching') {
                        setFilters((prev) => ({ ...prev, continue_watching: true }));
                      } else {
                        setFilters((prev) => ({ ...prev, continue_watching: false, sort_by: value }));
                      }
                      setVideoPage(1);
                    }}
                    aria-label="Sort by"
                  >
                    <option value="recent">Recent</option>
                    <option value="name">Name</option>
                    <option value="duration">Duration</option>
                    <option value="actress">Actress</option>
                    <option value="rating">Rating</option>
                    <option value="watched_first">Watched first</option>
                    <option value="unwatched_first">Unwatched first</option>
                    <option value="continue_watching">Last played</option>
                  </select>
                  <button
                    onClick={() => updateFilter('sort_dir', filters.sort_dir === 'desc' ? 'asc' : 'desc')}
                    disabled={!filters.continue_watching && ['watched_first', 'unwatched_first'].includes(filters.sort_by)}
                    title={filters.sort_dir === 'desc' ? 'Descending order' : 'Ascending order'}
                    aria-label="Toggle sort direction"
                  >
                    {filters.sort_dir === 'desc' ? '↓' : '↑'}
                  </button>
                </div>

                <button
                  className={filters.group_by_actress ? 'btn-primary' : ''}
                  aria-label="Group by actress" title="Group by actress"
                  aria-pressed={filters.group_by_actress}
                  onClick={() => updateFilter('group_by_actress', !filters.group_by_actress)}
                >
                  <Layers size={15} />
                </button>

                <button data-testid="selection-toolbar" aria-label="Select all on page"
                  title="Select all on page (Ctrl+A)" disabled={!showVideos || !videos.length}
                  onClick={() => { setSelectedIds(videos.map((item) => item.id)); setLastSelectedId(null); }}>
                  <CheckSquare size={15} />
                </button>

                <SegmentedGlass role="group" aria-label="Videos layout mode" data-testid="video-view-mode-switch">
                  <button
                    className={videoViewMode === 'small' ? 'is-active' : ''}
                    aria-label="Small" aria-pressed={videoViewMode === 'small'}
                    onClick={() => setAndPersistViewMode('small')}
                    title="Small compact grid view"
                  >
                    <Grid3x3 size={15} />
                  </button>
                  <button
                    className={videoViewMode === 'medium' ? 'is-active' : ''}
                    aria-label="Medium" aria-pressed={videoViewMode === 'medium'}
                    onClick={() => setAndPersistViewMode('medium')}
                    title="Medium balanced grid view"
                  >
                    <Grid2x2 size={15} />
                  </button>
                  <button
                    className={videoViewMode === 'large' ? 'is-active' : ''}
                    aria-label="Large" aria-pressed={videoViewMode === 'large'}
                    onClick={() => setAndPersistViewMode('large')}
                    title="Large showcase grid view"
                  >
                    <Maximize2 size={15} />
                  </button>
                  <button
                    className={videoViewMode === 'list' ? 'is-active' : ''}
                    aria-label="List" aria-pressed={videoViewMode === 'list'}
                    onClick={() => setAndPersistViewMode('list')}
                    title="Compact list view"
                  >
                    <List size={15} />
                  </button>
                </SegmentedGlass>
              </div>
            </header>

            {/* Expandable Filter & Contextual Batch Bar */}
            {showFilters && (
              <div className="filter-bar video-filters">
                <select aria-label="Filter by folder" value={filters.source_id ?? ''} onChange={(e) => updateFilter('source_id', e.target.value ? Number(e.target.value) : null)}>
                  <option value="">All folders</option>
                  {sources.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
                </select>
                <select aria-label="Filter by keyword" value={filters.keyword} onChange={(e) => updateFilter('keyword', e.target.value)}>
                  <option value="">All keywords</option>
                  {facets.keywords.map((k) => <option key={k.tag} value={k.tag}>{k.tag} ({k.count})</option>)}
                </select>
                <select aria-label="Filter by format" value={filters.ext} onChange={(e) => updateFilter('ext', e.target.value)}>
                  <option value="">All formats</option>
                  {facets.formats.map((f) => <option key={f} value={f}>{f.toUpperCase()}</option>)}
                </select>
                <select aria-label="Filter by resolution" value={filters.resolution} onChange={(e) => updateFilter('resolution', e.target.value)}>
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
                <select aria-label="Filter by rating" value={filters.rating} onChange={(e) => updateFilter('rating', e.target.value)}>
                  <option value="">All ratings</option>
                  {RATING_OPTIONS.map((r) => <option key={r} value={r}>{r}</option>)}
                  <option value="unrated">Unrated</option>
                </select>
                <input
                  type="number"
                  min={0}
                  aria-label="Minimum duration in seconds"
                  placeholder="Min sec"
                  value={filters.duration_min}
                  onChange={(e) => updateFilter('duration_min', e.target.value)}
                />
                <input
                  type="number"
                  min={0}
                  aria-label="Maximum duration in seconds"
                  placeholder="Max sec"
                  value={filters.duration_max}
                  onChange={(e) => updateFilter('duration_max', e.target.value)}
                />
                {filters.duration_min && filters.duration_max && Number(filters.duration_min) > Number(filters.duration_max) && (
                  <span style={{ color: 'var(--danger-700)', fontSize: 12 }}>Min &gt; Max</span>
                )}
                <button onClick={clearFilters}>Reset</button>

                <div className="video-library-actions">
                  <strong>Library tools</strong>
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
                    <button className="btn-primary" disabled={bulkBusy} onClick={handleBulkApplyPending}>
                      <Tag size={13} /> Apply {facets.pending_tag_count} detected keywords
                    </button>
                  )}
                </div>
              </div>
            )}

            {activeFilterChips.length > 0 && (
              <div className="active-chips-bar" data-testid="active-filter-chips">
                {activeFilterChips.map((chip) => (
                  <button key={chip.key} className="badge badge-accent chip-dismiss" onClick={chip.clear}>
                    {chip.label} <X size={11} />
                  </button>
                ))}
                <button
                  className="btn-quiet"
                  style={{ padding: '2px 8px', fontSize: 12 }}
                  onClick={clearFilters}
                >
                  Clear all
                </button>
              </div>
            )}

            {/* Video Catalogue Grid */}
            <div className="content-scroll" ref={contentScrollRef}>
              {backendConnecting && (
                <div className="panel panel-warn">
                  Starting vHotpot local backend… connecting to 127.0.0.1:18421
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
                      <h2 style={{ marginBottom: 8 }}>{activeFilterChips.length > 1 ? "No in-progress videos match these filters" : "Nothing to continue"}</h2>
                      <p style={{ color: 'var(--text-secondary)', marginTop: 0 }}>
                        Videos you leave in progress appear here after five seconds of playback.
                      </p>
                      <button onClick={clearFilters}>Show all videos</button>
                    </>
                  ) : (
                    <>
                      <h2 style={{ marginBottom: 8 }}>No videos match right now</h2>
                      <p style={{ color: 'var(--text-secondary)', marginTop: 0 }}>
                        {activeFilterChips.length > 0
                          ? 'Try clearing or adjusting your active search and filters.'
                          : <>Add a local folder under <strong>Folders</strong> and run <strong>Scan for new or changed videos</strong>. Face Scan and Auto Grouping come after videos appear. Adjust search and filters if the library is already ingested.</>}
                      </p>
                      <div style={{ display: 'flex', gap: 8, justifyContent: 'center', flexWrap: 'wrap' }}>
                        {activeFilterChips.length > 0 && (
                          <button
                            className="btn-primary"
                            onClick={clearFilters}
                          >
                            Reset filters
                          </button>
                        )}
                        <button className={activeFilterChips.length > 0 ? '' : 'btn-primary'} onClick={() => setTab('folders')}>Open Folders</button>
                      </div>
                    </>
                  )}
                </div>
              ) : (
                groupedSections.map((section, idx) => (
                  <div key={section.items[0]?.primary_actress_id ?? section.heading ?? idx} style={{ marginBottom: 24 }}>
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
                          onMouseEnter={() => { hoveredVideoIdRef.current = v.id; }}
                          onMouseLeave={() => { if (hoveredVideoIdRef.current === v.id) hoveredVideoIdRef.current = null; }}
                        >
                          {/* Main Face Thumbnail FIRST + separately clickable Screenshot Sheet / Still BESIDE it in 1 card */}
                          <div className={v.has_sheet || v.has_still ? 'video-card-media' : 'video-card-media is-single'}>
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
                                      const checked = e.target.checked;
                                      setSelectedIds((prev) => checked
                                        ? Array.from(new Set([...prev, ...range]))
                                        : prev.filter((id) => !range.includes(id)));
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

                            {(v.has_sheet || v.has_still) && <button
                              className="video-card-still-btn"
                              onClick={() => handleOpenSheetForVideo(v)}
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
                            </button>}
                          </div>

                          <div className="video-card-body">
                            <button type="button" className="video-card-title" title={v.title} onClick={() => handleOpenVideo(v.id)}>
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
                                  onClick={() => v.primary_actress_id && handleOpenActressFromVideo(v.primary_actress_id)}
                                >
                                  {v.primary_actress_name}
                                </button>
                              )}
                            </div>
                            <div className="video-card-actions" data-testid={`video-hover-actions-${v.id}`}>
                              <button className="video-play"
                                title={v.playback_position_sec && v.playback_position_sec >= 5 ? `Resume at ${formatDuration(v.playback_position_sec)}` : 'Play video'}
                                onClick={() => setPlayingVideo(v)}>
                                <Play size={13} fill="currentColor" />
                                {(v.playback_position_sec ?? 0) >= 5 ? 'Resume' : 'Play'}
                              </button>
                              <label className="video-rating" title={v.rating || 'Rate video (1–4)'}>
                                <Star size={15} fill={v.rating ? 'currentColor' : 'none'} />
                                {v.rating && <span>{v.rating}</span>}
                                <select aria-label={`Rate ${v.title}`} value={v.rating ?? ''}
                                  onChange={(e) => void updateVideo(v.id, { rating: RATING_OPTIONS.find((r) => r === e.target.value) ?? null })}>
                                  <option value="">Unrated</option>
                                  {RATING_OPTIONS.map((rating) => <option key={rating} value={rating}>{rating}</option>)}
                                </select>
                              </label>
                              <button className="btn-quiet" title={v.watched ? 'Mark unwatched' : 'Mark watched'}
                                aria-label={v.watched ? 'Mark unwatched' : 'Mark watched'}
                                onClick={() => void updateVideo(v.id, { watched: !v.watched })}>
                                {v.watched ? <Eye size={16} /> : <EyeOff size={16} />}
                              </button>
                              <button className="btn-quiet" aria-label="Quick view" title="Quick view (Enter)" onClick={() => setDrawerVideoId(v.id)}>
                                <PanelRight size={16} />
                              </button>
                            </div>
                          </div>
                        </article>
                      ))}
                    </div>
                  </div>
                ))
              )}

            </div>
            {showVideos && videoTotal > 0 && (
              <nav className="pagination-bar video-pagination" aria-label="Video pages" data-testid="video-pagination">
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span>Per page</span>
                  <select
                    aria-label="Videos per page" value={videoPageSize}
                    onChange={(e) => { setVideoPageSize(Number(e.target.value) as PageSize); setVideoPage(1); }}
                  >
                    {PAGE_SIZE_OPTIONS.map((ps) => <option key={ps} value={ps}>{ps}</option>)}
                  </select>
                  <span style={{ color: 'var(--text-muted)', fontSize: 12.5 }}>
                    <AnimatedNumber value={(videoPage - 1) * videoPageSize + 1} />–<AnimatedNumber value={Math.min(videoTotal, videoPage * videoPageSize)} /> of <AnimatedNumber value={videoTotal} />
                  </span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  {videoTotalPages > 3 && <button aria-label="First page" title="First page" disabled={videoPage <= 1} onClick={() => setVideoPage(1)}>«</button>}
                  <button disabled={videoPage <= 1} onClick={() => setVideoPage((p) => Math.max(1, p - 1))}>Previous</button>
                  <span aria-live="polite" data-testid="video-page-indicator">Page <AnimatedNumber value={videoPage} /> of <AnimatedNumber value={videoTotalPages} /></span>
                  <button disabled={videoPage >= videoTotalPages} onClick={() => setVideoPage((p) => Math.min(videoTotalPages, p + 1))}>Next</button>
                  {videoTotalPages > 3 && <button aria-label="Last page" title="Last page" disabled={videoPage >= videoTotalPages} onClick={() => setVideoPage(videoTotalPages)}>»</button>}
                </div>
              </nav>
            )}
            <AnimatePresence>
              {drawerVideoId !== null && selectedVideoId === null && (
                <VideoQuickDrawer
                  key="video-quick-drawer"
                  videoId={drawerVideoId}
                  profile={profile}
                  onClose={() => setDrawerVideoId(null)}
                  onExpand={() => { const id = drawerVideoId; setDrawerVideoId(null); if (id) handleOpenVideo(id); }}
                  onPlay={(loadedVid) => {
                    const found = loadedVid || videos.find((item) => item.id === drawerVideoId);
                    if (found) setPlayingVideo(found);
                  }}
                  onOpenSheet={(loadedVid) => {
                    setDrawerVideoId(null);
                    void handleOpenSheetForVideo(loadedVid);
                  }}
                  onMutated={() => { invalidateProfileCache(profile); setRefreshToken((t) => t + 1); }}
                />
              )}
            </AnimatePresence>
            {selectedIds.length > 0 && (
              <div className="batch-action-bar" data-testid="batch-action-bar">
                <strong><AnimatedNumber value={selectedIds.length} /> selected</strong>
                <button onClick={clearVideoSelection} aria-label="Clear selection" title="Clear selection"><X size={14} /></button>
                {(() => {
                  const runBulk = async (payload: Record<string, unknown>, okMsg: string, clearInputs?: () => void) => {
                    if (bulkBusy) return;
                    const reqProfile = profile;
                    const reqEpoch = epoch;
                    setBulkBusy(true);
                    try {
                      await apiRequest('/api/videos/bulk', {
                        method: 'POST',
                        body: JSON.stringify({ video_ids: selectedIds, ...payload }),
                      });
                      if (profileRef.current !== reqProfile || epochRef.current !== reqEpoch) return;
                      clearInputs?.();
                      clearVideoSelection();
                      invalidateProfileCache(profile, true);
                      setRefreshToken((t) => t + 1);
                      pushToast(okMsg);
                    } catch (err: any) {
                      if (profileRef.current !== reqProfile || epochRef.current !== reqEpoch) return;
                      pushToast(err?.message || 'Bulk action failed', 'err');
                    } finally {
                      setBulkBusy(false);
                    }
                  };
                  return (
                    <>
                      <input value={batchTag} onChange={(e) => setBatchTag(e.target.value)} placeholder="Tag" aria-label="Batch tag" disabled={bulkBusy} />
                      <button disabled={bulkBusy || !batchTag.trim()} onClick={() => void runBulk({ action: 'add_tags', tags: [batchTag.trim()] }, `Added tag "${batchTag.trim()}"`, () => setBatchTag(''))}>Add tag</button>
                      <button disabled={bulkBusy || !batchTag.trim()} onClick={() => void runBulk({ action: 'remove_tags', tags: [batchTag.trim()] }, `Removed tag "${batchTag.trim()}"`, () => setBatchTag(''))}>Remove tag</button>
                      <select value={batchActressId} onChange={(e) => setBatchActressId(e.target.value)} aria-label="Assign actress" disabled={bulkBusy}>
                        <option value="">Assign actress</option>
                        {(facets.actresses || []).map((af) => <option key={af.id} value={af.id}>{af.display_name}</option>)}
                      </select>
                      <button disabled={bulkBusy || !batchActressId} onClick={() => void runBulk({ action: 'assign_actress', actress_id: Number(batchActressId) }, 'Assigned actress to selection', () => setBatchActressId(''))}>Assign</button>
                      <select value={batchRating} onChange={(e) => setBatchRating(e.target.value)} aria-label="Set rating" disabled={bulkBusy}>
                        <option value="">Set rating</option>
                        {RATING_OPTIONS.map((r) => <option key={r} value={r}>{r}</option>)}
                        <option value="__unrated__">Unrated</option>
                      </select>
                      <button
                        disabled={bulkBusy || !batchRating}
                        onClick={() => void runBulk(
                          { action: 'set_rating', rating: batchRating === '__unrated__' ? null : batchRating },
                          batchRating === '__unrated__' ? 'Cleared ratings for selection' : `Rated selection ${batchRating}`,
                          () => setBatchRating(''),
                        )}
                      >
                        Rate
                      </button>
                      <button disabled={bulkBusy} onClick={() => void runBulk({ action: 'mark_watched' }, 'Marked selection watched')}>Mark watched</button>
                      <button disabled={bulkBusy} onClick={() => void runBulk({ action: 'mark_unwatched' }, 'Marked selection unwatched')}>Mark unwatched</button>
                      <button disabled={bulkBusy} onClick={() => void runBulk({ action: 'refresh_thumbnails' }, 'Started thumbnail refresh for the selection')}>Refresh thumbnails</button>
                      <button
                        className="btn-danger"
                        disabled={bulkBusy}
                        onClick={() => {
                          const chosen = videos.filter((item) => selectedIds.includes(item.id));
                          setDeleteTarget({
                            kind: 'video',
                            videoId: selectedIds[0],
                            videoIds: selectedIds,
                            title: chosen.length === 1 ? chosen[0].title : `${selectedIds.length} selected videos`,
                            pcPath: chosen.length === 1 ? chosen[0].path : `${selectedIds.length} catalogue entries`,
                          });
                        }}
                      >
                        Delete
                      </button>
                    </>
                  );
                })()}
              </div>
            )}
          </>
        ) : tab === 'folders' ? (
          <FoldersView
            key={`${profile}:${epoch}`}
            profile={profile}
            epoch={epoch}
            refreshToken={refreshToken}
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
            onOpenSheetInline={(videoId, title) => setInlineSheet({ videoId, title })}
            scrollContainerRef={contentScrollRef}
            pendingScrollYRef={pendingScrollYRef}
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
        </PaneStage>
      </main>

      {/* Modals & Overlays */}
      <AnimatePresence>
        {showProfileModal && (
          <ProfileSwitchModal
            key="profile-switch"
            state={profileState}
            onClose={() => setShowProfileModal(false)}
            onSwitched={applySwitchedProfile}
          />
        )}
      </AnimatePresence>

      <AnimatePresence>
        {legacyInfo?.detected && (
          <LegacyMigrationModal
            key="legacy-migrate"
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
      </AnimatePresence>

      <AnimatePresence>
        {deleteTarget && (
          <DeleteConfirmModal
            key="delete-confirm"
            target={deleteTarget}
            onClose={() => setDeleteTarget(null)}
            onDeleted={() => {
              invalidateProfileCache(profile, true);
              clearVideoSelection();
              if (deleteTarget.kind === 'folder' && deleteTarget.sourceId != null && filters.source_id === deleteTarget.sourceId) {
                setFilters((prev) => ({ ...prev, source_id: null }));
                setVideoPage(1);
              }
              if (selectedVideoId !== null) {
                handleBack();
              }
              if (drawerVideoId !== null) {
                setDrawerVideoId(null);
              }
              setRefreshToken((t) => t + 1);
            }}
          />
        )}
      </AnimatePresence>

      <AnimatePresence>
        {inlineSheet && (
          <ModalFrame
            key="inline-sheet"
            backdropStyle={{ padding: 0 }}
            cardClassName="sheet-inline-stage"
          >
            <SheetViewerWindow
              videoId={inlineSheet.videoId}
              title={inlineSheet.title}
              profile={profile}
              epoch={epoch}
              onClose={() => setInlineSheet(null)}
            />
          </ModalFrame>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {showSaveCollectionModal && (
          <SaveCollectionModal
            key="save-collection"
            filters={filters}
            folderName={filters.source_id !== null ? sources.find((s) => s.id === filters.source_id)?.name : undefined}
            actressName={filters.actress_id !== null ? (facets.actresses || []).find((a) => a.id === filters.actress_id)?.display_name : undefined}
            onClose={() => setShowSaveCollectionModal(false)}
            onSaved={(name) => {
              loadSideMetadata();
              pushToast(`Saved collection "${name}"`);
            }}
          />
        )}
      </AnimatePresence>

      <AnimatePresence>
        {stillPreview !== null && (
          <ModalFrame
            key="still-preview"
            onBackdropClick={() => setStillPreview(null)}
            cardClassName="still-preview-stage"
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
          </ModalFrame>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {playingVideo && (
          <VideoPlayerModal
            key="pc-video-player"
            video={playingVideo}
            onClose={() => {
              setPlayingVideo(null);
              invalidateProfileCache(profile);
              setRefreshToken((t) => t + 1);
            }}
          />
        )}
      </AnimatePresence>

      <div className="toast-stack" aria-live="polite">
        <AnimatePresence>
          {toasts.map((t) => (
            <motion.div
              key={t.id}
              className={`toast-item ${t.tone === 'err' ? 'toast-err' : ''}`}
              initial={reduceMotion ? false : { opacity: 0, y: 12, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={reduceMotion ? undefined : { opacity: 0, y: 8, scale: 0.98 }}
              transition={{ duration: reduceMotion ? 0 : MOTION.toastIn, ease: EASE_OUT }}
            >
              <span>{t.text}</span>
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
    </div>
  );
};

export default App;
