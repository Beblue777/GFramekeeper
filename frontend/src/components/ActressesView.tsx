import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle, ArrowLeft, Check, Film, Globe, Grid, Grid2x2, Grid3x3, Heart, Image, List, Maximize2, Merge, Pencil, Pin, Plus, ScanFace, Scissors, Sparkles, Upload, Users, X,
} from 'lucide-react';
import { apiRequest, assetUrl, formatDuration, openSheetViewerNative, sheetImageUrl, stillImageUrl } from '../api/client';
import { fetchCachedPage, getCachedPage, invalidateProfileCache, type CataloguePage, type FetchCachedResult } from '../api/cache';
import { CatalogueStatus, type PageState } from './CatalogueStatus';
import { WatchProgressBar } from './WatchProgressBar';
import { LibraryPipelineGuide } from './LibraryPipelineGuide';
import { AnimatePresence } from 'motion/react';
import { AnimatedNumber } from './AnimatedNumber';
import { ModalFrame } from './ModalFrame';
import { SegmentedGlass } from './SegmentedGlass';
import {
  PAGE_SIZE_OPTIONS,
  type ActressItem,
  type AnchorFace,
  type MergeProvenance,
  type PageSize,
  type PortraitCandidate,
  type ProfileId,
  type ReviewHistoryItem,
  type ReviewLearningStats,
  type SourceFolder,
  type SplitClusterPreview,
  type SuggestedMerge,
  type VideoItem,
} from '../types';

type ActressSortBy = 'videos' | 'name' | 'recent';
type ActressNamedFilter = 'all' | 'named' | 'unnamed';
type NoticeState = { kind: 'info' | 'success' | 'error'; text: string; undoHistoryId?: number } | null;

const MAX_ANCHOR_FACES = 5;

function humanizeMergeReason(reason: string, reasonLabel?: string): string {
  if (reasonLabel && reasonLabel.trim()) return reasonLabel.trim();
  const cleaned = (reason || '').split('|', 1)[0].replace(/_/g, ' ').trim();
  if (!cleaned) return 'Close match that Auto Grouping would not decide alone';
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
}

function ReviewSide({ pair, side, profile, onOpenVideo, onInspect }: {
  pair: SuggestedMerge;
  side: 'a' | 'b';
  profile: ProfileId;
  onOpenVideo: (id: number) => void;
  onInspect: (id: number) => void;
}) {
  const [selected, setSelected] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState<string[]>([]);
  const name = pair[`name_${side}`];
  const count = pair[`videos_${side}`];
  const crops = Array.from(new Set([pair[`crop_${side}`], ...(pair[`crops_${side}`] ?? [])]))
    .filter((crop): crop is string => !!crop && !unavailable.includes(crop))
    .slice(0, 6);
  const preview = selected && crops.includes(selected) ? selected : crops[0];
  const source = pair[`crop_videos_${side}`]?.[preview];
  const video = source ?? pair[`video_${side}`];
  const markUnavailable = (crop: string) => setUnavailable((prev) => prev.includes(crop) ? prev : [...prev, crop]);

  return (
    <div>
      <strong>{name}</strong>{pair[`named_${side}`] ? '' : ' · unnamed'}
      {preview ? (
        <img key={preview} className="review-portrait" data-testid={`review-preview-${side}`}
          src={assetUrl(profile, preview)} alt={name} onError={() => markUnavailable(preview)} />
      ) : (
        <div className="media-placeholder review-portrait">No crop available</div>
      )}
      {crops.length > 1 && (
        <div className="review-crop-row">
          {crops.map((crop, index) => (
            <button type="button" key={crop} className={`review-crop-btn${preview === crop ? ' is-active' : ''}`}
              data-testid={`review-crop-${side}-${index}`} aria-label={`View crop ${index + 1} for ${name}`}
              aria-pressed={preview === crop} onClick={() => setSelected(crop)}>
              <img src={assetUrl(profile, crop)} alt="" onError={() => markUnavailable(crop)} />
            </button>
          ))}
        </div>
      )}
      <div className="review-video">
        {count} {count === 1 ? 'video' : 'videos'}
        {video && <> · <button type="button" className="btn-quiet" onClick={() => onOpenVideo(video.id)}>
          {source ? 'Source' : 'Example'} · {video.title}
        </button></>}
      </div>
      <button className="btn-quiet" onClick={() => onInspect(pair[`actress_${side}`])}>Inspect card</button>
    </div>
  );
}

interface TeachPair {
  video_a: number;
  video_b: number;
  filename_a: string;
  filename_b: string;
  actress_a: number | null;
  actress_b: number | null;
  name_a?: string;
  name_b?: string;
  crop_a: string | null;
  crop_b: string | null;
  score: number;
}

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
  onOpenSheetInline?: (videoId: number, title: string) => void;
  scrollContainerRef?: React.RefObject<HTMLDivElement | null>;
  pendingScrollYRef?: React.MutableRefObject<number | null>;
}

export const ActressesView: React.FC<ActressesViewProps> = ({
  profile, epoch, sources, refreshToken,
  page, pageSize, favoritesOnly, searchQuery,
  onPageChange, onPageSizeChange, onFavoritesOnlyChange, onSearchQueryChange,
  selectedActressId, onSelectActress, onOpenVideo, onOpenSheetInline,
  scrollContainerRef, pendingScrollYRef,
}) => {
  const [items, setItems] = useState<ActressItem[]>([]);
  const [total, setTotal] = useState(0);
  const [totalPages, setTotalPages] = useState(1);
  const [renamingId, setRenamingId] = useState<number | null>(null);
  const [renameDraft, setRenameDraft] = useState('');
  const [mergeSelected, setMergeSelected] = useState<number[]>([]);
  const [mergeConfirmOpen, setMergeConfirmOpen] = useState(false);
  const [mergeBusy, setMergeBusy] = useState(false);
  const [scanFolderId, setScanFolderId] = useState<string>('');
  const [jobBusy, setJobBusy] = useState(false);
  const [notice, setNotice] = useState<NoticeState>(null);

  const [sortBy, setSortBy] = useState<ActressSortBy>(() => {
    try {
      const saved = typeof window !== 'undefined' ? window.localStorage.getItem('vh_actress_sort_by') : null;
      if (saved === 'videos' || saved === 'name' || saved === 'recent') return saved;
      return 'videos';
    } catch {
      return 'videos';
    }
  });
  const [namedFilter, setNamedFilter] = useState<ActressNamedFilter>('all');

  const setAndPersistSortBy = (next: ActressSortBy) => {
    setSortBy(next);
    onPageChange(1);
    try { window.localStorage.setItem('vh_actress_sort_by', next); } catch { /* ignore */ }
  };

  // Online lookup state
  const [lookupStatus, setLookupStatus] = useState<{ enabled: boolean; has_api_key: boolean } | null>(null);
  const [lookupPanelOpen, setLookupPanelOpen] = useState(false);
  const [enableIncrementalGrouping, setEnableIncrementalGrouping] = useState<boolean>(false);
  const [lookupKeyInput, setLookupKeyInput] = useState('');
  const [lookupConfirm, setLookupConfirm] = useState<any | null>(null);
  const [lookupResult, setLookupResult] = useState<any | null>(null);
  const [lookupBusy, setLookupBusy] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState('');
  const detailSeqRef = useRef(0);
  const detailAbortRef = useRef<AbortController | null>(null);
  const selectedActressIdRef = useRef(selectedActressId);
  selectedActressIdRef.current = selectedActressId;
  const sessionKeyRef = useRef(`${profile}:${epoch}`);
  sessionKeyRef.current = `${profile}:${epoch}`;
  const pendingSplitActressRef = useRef<number | null>(null);
  const selectedFaceRef = useRef<{ videoId: number; observationId: number } | null>(null);
  const batchSeparateBusyRef = useRef(false);

  // Drill-down detail state
  const [detail, setDetail] = useState<{
    actress: ActressItem & { notes?: string };
    videos: VideoItem[];
    portrait_candidates: PortraitCandidate[];
    anchor_faces?: AnchorFace[];
    merge_provenance?: MergeProvenance[];
    prototypes?: Array<{ proto_index: number; crop_asset_rel?: string | null }>;
  } | null>(null);
  const [splitOpen, setSplitOpen] = useState(false);
  const [splitPreview, setSplitPreview] = useState<{ can_split: boolean; clusters: SplitClusterPreview[]; reason?: string | null } | null>(null);
  const [splitBusy, setSplitBusy] = useState(false);
  const [separatingVideoId, setSeparatingVideoId] = useState<number | null>(null);
  const [selectedVideoIds, setSelectedVideoIds] = useState<number[]>([]);
  const [lastSelectedVideoId, setLastSelectedVideoId] = useState<number | null>(null);
  const [batchSeparateBusy, setBatchSeparateBusy] = useState(false);
  const [learningNotice, setLearningNotice] = useState<{ count: number; message: string } | null>(null);
  const [anchorBusy, setAnchorBusy] = useState(false);
  const [outliersOnly, setOutliersOnly] = useState(false);
  const [outlierFirst, setOutlierFirst] = useState(false);
  const [flagBusy, setFlagBusy] = useState(false);
  const [movePanelOpen, setMovePanelOpen] = useState(false);
  const [moveTargets, setMoveTargets] = useState<Array<{ actress_id: number; name: string; score: number }>>([]);
  const [newActressName, setNewActressName] = useState('');
  const [alsoLikelyWrong, setAlsoLikelyWrong] = useState<Array<{ video_id: number; title: string; score: number; crop_asset_rel?: string | null }>>([]);
  const [focusedVideoId, setFocusedVideoId] = useState<number | null>(null);
  const [selectedFace, setSelectedFace] = useState<{ videoId: number; observationId: number } | null>(null);
  selectedFaceRef.current = selectedFace;
  const [editingNotes, setEditingNotes] = useState(false);
  const [notesDraft, setNotesDraft] = useState('');

  // Suggested merge review state
  const [suggested, setSuggested] = useState<SuggestedMerge[]>([]);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [reviewLoading, setReviewLoading] = useState(false);
  const [reviewIndex, setReviewIndex] = useState(0);
  const [resolveBusy, setResolveBusy] = useState(false);
  const [reviewStats, setReviewStats] = useState({ reviewed: 0, merged: 0, different: 0, skipped: 0 });
  const reviewCardRef = useRef<HTMLDivElement | null>(null);
  const queueRequest = useRef(0);
  const reviewSession = useRef(0);
  const savingDecision = useRef(false);
  const [pendingTotal, setPendingTotal] = useState(0);
  const [skippedTotal, setSkippedTotal] = useState(0);
  const [showSkipped, setShowSkipped] = useState(false);
  const [reviewPage, setReviewPage] = useState(1);
  const [reviewPages, setReviewPages] = useState(1);
  const reviewTotal = showSkipped ? skippedTotal : pendingTotal;
  const [reviewError, setReviewError] = useState('');
  const [reviewRefresh, setReviewRefresh] = useState(0);
  const [helpOpen, setHelpOpen] = useState(false);
  const [teachPairs, setTeachPairs] = useState<TeachPair[]>([]);
  const [teachIndex, setTeachIndex] = useState(0);
  const [teachBusy, setTeachBusy] = useState(false);
  const [teachNotice, setTeachNotice] = useState('');
  const [adapterNote, setAdapterNote] = useState('');
  const [reviewHistory, setReviewHistory] = useState<ReviewHistoryItem[]>([]);
  const [learningStats, setLearningStats] = useState<ReviewLearningStats | null>(null);
  const [bulkConfirm, setBulkConfirm] = useState<'same_person' | 'different' | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);

  const [aliasDraft, setAliasDraft] = useState('');
  const [actressViewMode, setActressViewMode] = useState<'small' | 'medium' | 'large' | 'list'>(() => {
    try {
      const saved = typeof window !== 'undefined' ? window.localStorage.getItem('vh_actress_view_mode') : null;
      if (saved === 'small' || saved === 'medium' || saved === 'large' || saved === 'list') return saved;
      return 'medium';
    } catch {
      return 'medium';
    }
  });
  const setAndPersistActressViewMode = (mode: 'small' | 'medium' | 'large' | 'list') => {
    setActressViewMode(mode);
    try { window.localStorage.setItem('vh_actress_view_mode', mode); } catch { /* ignore */ }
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

  const localScrollRef = useRef<HTMLDivElement | null>(null);
  const setScrollNode = (node: HTMLDivElement | null) => {
    localScrollRef.current = node;
    if (scrollContainerRef && 'current' in scrollContainerRef) {
      (scrollContainerRef as React.MutableRefObject<HTMLDivElement | null>).current = node;
    }
  };
  const restoreScrollIfPending = () => {
    if (!pendingScrollYRef || pendingScrollYRef.current === null) return;
    const targetY = pendingScrollYRef.current;
    pendingScrollYRef.current = null;
    window.requestAnimationFrame(() => {
      if (localScrollRef.current) localScrollRef.current.scrollTop = targetY;
    });
  };

  useEffect(() => {
    if (!searchQuery) {
      setDebouncedSearch('');
      return;
    }
    const timer = window.setTimeout(() => setDebouncedSearch(searchQuery), 180);
    return () => window.clearTimeout(timer);
  }, [searchQuery]);

  // Reset profile-scoped UI state whenever switching profile or epoch
  useEffect(() => {
    setMergeSelected([]);
    setSuggested([]);
    setPendingTotal(0);
    setSkippedTotal(0);
    setShowSkipped(false);
    setReviewPage(1);
    setReviewPages(1);
    setReviewLoading(false);
    setReviewError('');
    setResolveBusy(false);
    savingDecision.current = false;
    setReviewOpen(false);
    setReviewIndex(0);
    setBulkConfirm(null);
    setHistoryOpen(false);
    setReviewHistory([]);
    setLearningStats(null);
    setHelpOpen(false);
    setTeachPairs([]);
    setTeachIndex(0);
    setTeachNotice('');
    setAdapterNote('');
    setLookupConfirm(null);
    setLookupResult(null);
    setScanFolderId('');
  }, [profile, epoch]);

  // Reset transient per-actress UI state whenever switching actress, profile, or epoch
  useEffect(() => {
    setSplitOpen(false);
    setSplitPreview(null);
    setMovePanelOpen(false);
    setMoveTargets([]);
    setSelectedFace(null);
    setAlsoLikelyWrong([]);
    setFocusedVideoId(null);
    setNewActressName('');
    setRenamingId(null);
    setRenameDraft('');
    setAliasDraft('');
    setNotice(null);
    setOutliersOnly(false);
    setSelectedVideoIds([]);
    setLastSelectedVideoId(null);
    setLearningNotice(null);
    setMergeConfirmOpen(false);
    setEditingNotes(false);
    setNotesDraft('');
  }, [selectedActressId, profile, epoch]);

  // One request owns the queue. Refreshes cannot overwrite a newer session or decision.
  useEffect(() => () => { reviewSession.current++; }, [profile, epoch]);
  useEffect(() => {
    if (selectedActressId !== null || resolveBusy) return;
    const request = ++queueRequest.current;
    if (reviewOpen) setReviewLoading(true);
    const params = new URLSearchParams();
    if (!reviewOpen) params.set('counts_only', 'true');
    if (showSkipped) params.set('skipped', 'true');
    if (reviewPage > 1) params.set('page', String(reviewPage));
    const suffix = params.size ? `?${params}` : '';
    apiRequest<{
      items: SuggestedMerge[]; total?: number; page?: number; pages?: number;
      pending_total?: number; skipped_total?: number;
    }>(`/api/actresses/suggested-merges${suffix}`)
      .then((res) => {
        if (request !== queueRequest.current) return;
        if (!Array.isArray(res.items)) throw new Error('Invalid review response');
        const next = res.items;
        setReviewIndex((idx) => {
          const current = suggested[idx];
          const pos = current ? next.findIndex((item) => item.id === current.id) : -1;
          return pos >= 0 ? pos : Math.min(idx, Math.max(0, next.length - 1));
        });
        setSuggested(next);
        setPendingTotal(res.pending_total ?? res.total ?? next.length);
        setSkippedTotal(res.skipped_total ?? 0);
        setReviewPage(res.page ?? 1);
        setReviewPages(res.pages ?? 1);
        setReviewError('');
      })
      .catch(() => {
        if (request === queueRequest.current) setReviewError('Could not refresh close matches. Reload to check the remaining pairs.');
      })
      .finally(() => {
        if (request === queueRequest.current) setReviewLoading(false);
      });
    return () => { queueRequest.current++; };
  }, [profile, epoch, selectedActressId, resolveBusy, reviewOpen, reviewRefresh, refreshToken, galleryRefresh, showSkipped, reviewPage]);

  const switchReviewPage = (skipped: boolean, page = 1, index = 0) => {
    if (reviewLoading || savingDecision.current || (skipped === showSkipped && page === reviewPage)) return;
    queueRequest.current++;
    setReviewLoading(true);
    setSuggested([]);
    setReviewIndex(index);
    setReviewPage(page);
    setShowSkipped(skipped);
  };

  const moveReview = (direction: -1 | 1) => {
    const next = reviewIndex + direction;
    if (next >= 0 && next < suggested.length) {
      setReviewIndex(next);
    } else if (next < 0 && reviewPage > 1) {
      switchReviewPage(showSkipped, reviewPage - 1, Number.MAX_SAFE_INTEGER);
    } else if (next >= suggested.length && reviewPage < reviewPages) {
      switchReviewPage(showSkipped, reviewPage + 1);
    }
  };

  const activeReviewPairId =
    reviewOpen && suggested.length > 0
      ? suggested[Math.min(reviewIndex, suggested.length - 1)]?.id ?? null
      : null;
  const [nameChoice, setNameChoice] = useState<SuggestedMerge | null>(null);
  useEffect(() => setNameChoice(null), [suggested, activeReviewPairId, selectedActressId, reviewOpen]);
  const resolveSuggestedPair = async (
    pair: SuggestedMerge, action: 'same_person' | 'different' | 'skip' | 'restore', winnerId?: number,
  ) => {
    if (savingDecision.current || reviewLoading || reviewError) return;
    if (action === 'same_person' && pair.named_a && pair.named_b && pair.name_a !== pair.name_b && winnerId == null) {
      setNameChoice(pair);
      return;
    }
    setNameChoice(null);
    savingDecision.current = true;
    const session = reviewSession.current;
    queueRequest.current++;
    setResolveBusy(true);
    try {
      const resolved = await apiRequest<{ history_id?: number; label_counter_text?: string }>(`/api/actresses/suggested-merges/${pair.id}/resolve`, {
        method: 'POST',
        body: JSON.stringify({
          action, expected_pair: [pair.actress_a, pair.actress_b], expected_revision: pair.revision,
          winner_id: winnerId, from_skipped: showSkipped || undefined,
        }),
      });
      if (session !== reviewSession.current) return;
      if (action !== 'restore') setReviewStats((prev) => ({
        reviewed: prev.reviewed + 1,
        merged: prev.merged + (action === 'same_person' ? 1 : 0),
        different: prev.different + (action === 'different' ? 1 : 0),
        skipped: prev.skipped + (action === 'skip' ? 1 : 0),
      }));
      invalidateProfileCache(profile);
      if (action === 'same_person') refreshGallery();
      void loadReviewMeta();
      const undoHistoryId = resolved?.history_id;
      if (action === 'same_person' || action === 'different') {
        setNotice({
          kind: 'success',
          undoHistoryId,
          text: action === 'same_person'
            ? 'Merged the cards and saved your decision for the next grouping run.'
            : 'Kept as different people. Auto Grouping will keep these cards separate.',
        });
      } else {
        setNotice({
          kind: 'success',
          undoHistoryId: action === 'skip' ? undoHistoryId : undefined,
          text: action === 'skip' ? 'Parked as Not sure. You can review this pair later.' : 'Returned to Pending.',
        });
      }
    } catch (err: any) {
      if (session === reviewSession.current) setNotice({ kind: 'error', text: err?.message || 'Could not confirm the decision. Check the refreshed queue.' });
    } finally {
      if (session === reviewSession.current) {
        savingDecision.current = false;
        setReviewLoading(true);
        setResolveBusy(false);
      }
    }
  };

  const loadReviewMeta = async () => {
    try {
      const [history, stats] = await Promise.all([
        apiRequest<{ items: ReviewHistoryItem[] } & ReviewLearningStats>('/api/grouping/review/history'),
        apiRequest<ReviewLearningStats>('/api/grouping/review/stats'),
      ]);
      setReviewHistory(history.items || []);
      setLearningStats(stats);
    } catch {
      /* keep the last stats if the worker is briefly unavailable */
    }
  };

  const undoReview = async (historyId?: number) => {
    if (savingDecision.current || reviewLoading) return;
    savingDecision.current = true;
    const session = reviewSession.current;
    try {
      await apiRequest('/api/grouping/review/undo', {
        method: 'POST',
        body: JSON.stringify({ history_id: historyId ?? null }),
      });
      if (session !== reviewSession.current) return;
      invalidateProfileCache(profile);
      setNotice({ kind: 'success', text: 'Reversed the last grouping decision.' });
      setReviewRefresh((n) => n + 1);
      refreshGallery();
      if (selectedActressId) await loadDetail(selectedActressId);
      if (session !== reviewSession.current) return;
      void loadReviewMeta();
    } catch (err: any) {
      if (session !== reviewSession.current) return;
      setNotice({ kind: 'error', text: err?.message || 'Could not undo that decision.' });
    } finally {
      if (session === reviewSession.current) savingDecision.current = false;
    }
  };

  const openPartlySame = (pair: SuggestedMerge) => {
    const actressId = pair.videos_a >= pair.videos_b ? pair.actress_a : pair.actress_b;
    pendingSplitActressRef.current = actressId;
    onSelectActress(actressId);
  };

  useEffect(() => {
    const target = pendingSplitActressRef.current;
    if (target === null) return;
    if (selectedActressId !== target) {
      pendingSplitActressRef.current = null;
      return;
    }
    pendingSplitActressRef.current = null;
    apiRequest<{ can_split: boolean; clusters: SplitClusterPreview[]; reason?: string | null }>(
      `/api/actresses/${target}/split-preview`,
    )
      .then((preview) => {
        if (selectedActressIdRef.current !== target) return;
        setSplitPreview(preview);
        setSplitOpen(true);
      })
      .catch((err: any) => {
        if (selectedActressIdRef.current !== target) return;
        setNotice({ kind: 'error', text: err?.message || 'Could not open Split actress for this pair.' });
      });
  }, [selectedActressId]);

  const applyFlag = async (action: 'not_this_person' | 'move' | 'new_actress', targetId?: number) => {
    if (!detail || flagBusy) return;
    const actressId = detail.actress.id;
    const ids = selectedVideoIds.length ? selectedVideoIds : (focusedVideoId ? [focusedVideoId] : []);
    if (!selectedFace && ids.length === 0) {
      setNotice({ kind: 'info', text: 'Select a video or face first.' });
      return;
    }
    setFlagBusy(true);
    try {
      let res: { also_likely_wrong?: Array<{ video_id: number; title: string; score: number }>; history_id?: number; label_counter_text?: string };
      if (selectedFace) {
        res = await apiRequest(`/api/actresses/${detail.actress.id}/faces/${selectedFace.observationId}/flag`, {
          method: 'POST',
          body: JSON.stringify({ action, target_actress_id: targetId, new_name: newActressName || undefined }),
        });
      } else {
        res = await apiRequest(`/api/actresses/${detail.actress.id}/videos/flag`, {
          method: 'POST',
          body: JSON.stringify({
            video_ids: ids,
            action,
            target_actress_id: targetId,
            new_name: newActressName || undefined,
          }),
        });
      }
      invalidateProfileCache(profile);
      if (selectedActressIdRef.current !== actressId) return;
      setAlsoLikelyWrong(res.also_likely_wrong || []);
      setSelectedVideoIds([]);
      setSelectedFace(null);
      setMovePanelOpen(false);
      await loadDetail(actressId);
      if (selectedActressIdRef.current !== actressId) return;
      setNotice({
        kind: 'success',
        undoHistoryId: res.history_id,
        text: res.label_counter_text ? `Saved the correction. ${res.label_counter_text}` : 'Saved the correction for Auto Grouping.',
      });
      void loadReviewMeta();
    } catch (err: any) {
      if (selectedActressIdRef.current !== actressId) return;
      setNotice({ kind: 'error', text: err?.message || 'Could not flag the selected videos.' });
    } finally {
      setFlagBusy(false);
    }
  };

  const bulkResolveClearPairs = async (action: 'same_person' | 'different') => {
    if (savingDecision.current || reviewLoading || reviewError) return;
    const clear = suggested.filter((pair) => (
      action === 'same_person' ? pair.score >= 0.60 : pair.score <= 0.47
    ));
    const needsNameChoice = (pair: SuggestedMerge) => (
      action === 'same_person'
      && pair.named_a === true
      && pair.named_b === true
      && pair.name_a !== pair.name_b
    );
    const autoClear = clear.filter((pair) => !needsNameChoice(pair));
    if (!autoClear.length) {
      setNotice({
        kind: 'info',
        text: clear.length
          ? 'Named pairs with different names need a survivor choice. Resolve those one at a time.'
          : (action === 'same_person' ? 'No clearly same pairs on this page.' : 'No clearly different pairs on this page.'),
      });
      setBulkConfirm(null);
      return;
    }
    savingDecision.current = true;
    const session = reviewSession.current;
    queueRequest.current++;
    setResolveBusy(true);
    try {
      const outcome = await apiRequest<{ count?: number }>('/api/actresses/suggested-merges/bulk-resolve', {
        method: 'POST',
        body: JSON.stringify({
          confirm: true,
          items: autoClear.map((pair) => ({
            id: pair.id,
            action,
            expected_pair: [pair.actress_a, pair.actress_b],
            expected_revision: pair.revision,
            from_skipped: showSkipped || undefined,
          })),
        }),
      });
      invalidateProfileCache(profile);
      if (session !== reviewSession.current) return;
      const applied = outcome?.count ?? autoClear.length;
      const left = autoClear.length - applied;
      setNotice({
        kind: 'success',
        text: `Applied ${applied} clear ${action === 'same_person' ? 'same' : 'different'} decisions.${left > 0 ? ` ${left} overlapped an earlier merge. Check the refreshed queue.` : ''}`,
      });
      setBulkConfirm(null);
      if (action === 'same_person') refreshGallery();
      setReviewRefresh((n) => n + 1);
      void loadReviewMeta();
    } catch (err: any) {
      if (session !== reviewSession.current) return;
      setNotice({ kind: 'error', text: err?.message || 'Bulk review was rejected. Reload and try again.' });
    } finally {
      if (session === reviewSession.current) {
        savingDecision.current = false;
        setResolveBusy(false);
      }
    }
  };

  // Focus suggested merge card when review opens so screen readers / users orient cleanly
  useEffect(() => {
    if (reviewOpen && suggested.length > 0 && selectedActressId === null && !reviewError) {
      const timer = window.setTimeout(() => reviewCardRef.current?.focus(), 0);
      return () => window.clearTimeout(timer);
    }
  }, [reviewOpen, activeReviewPairId, selectedActressId, reviewError]);

  // Global keyboard shortcuts for Review Close Matches (safe when focus is on form fields or buttons)
  useEffect(() => {
    if (!reviewOpen || nameChoice || helpOpen || reviewLoading || reviewError || selectedActressId !== null || suggested.length === 0) return;
    if (lookupConfirm || lookupResult || mergeConfirmOpen || renamingId !== null || splitOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.repeat || e.isComposing || e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target instanceof HTMLElement ? e.target : null;
      if (target && target !== document.body && !reviewCardRef.current?.contains(target)) return;
      const tag = target?.tagName?.toUpperCase() || '';
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target?.isContentEditable) return;
      const onInteractive = Boolean(target?.closest('button, a, [role="button"]'));
      if (resolveBusy) return;
      const clampedIdx = Math.min(reviewIndex, suggested.length - 1);
      const pair = suggested[clampedIdx];
      if (!pair) return;
      if (e.key === 's' || e.key === 'S') {
        e.preventDefault();
        void resolveSuggestedPair(pair, 'same_person');
      } else if (e.key === 'd' || e.key === 'D') {
        e.preventDefault();
        void resolveSuggestedPair(pair, 'different');
      } else if (!showSkipped && (e.key === 'k' || e.key === 'K' || (e.key === ' ' && !onInteractive))) {
        e.preventDefault();
        void resolveSuggestedPair(pair, 'skip');
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        moveReview(1);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        moveReview(-1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [reviewOpen, nameChoice, helpOpen, showSkipped, reviewPage, reviewPages, reviewLoading, reviewError, selectedActressId, suggested, reviewIndex, resolveBusy, lookupConfirm, lookupResult, mergeConfirmOpen, renamingId, splitOpen]);

  // Capture-phase Escape handler for modals & inline edit states (prevents parent navigation Back)
  useEffect(() => {
    if (!lookupConfirm && !lookupResult && !mergeConfirmOpen && renamingId === null && !splitOpen && !movePanelOpen && !selectedFace && !bulkConfirm && !helpOpen && !reviewOpen) {
      return;
    }
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.preventDefault();
      e.stopImmediatePropagation();
      if (lookupConfirm || lookupResult) {
        if (!lookupBusy) {
          setLookupConfirm(null);
          setLookupResult(null);
        }
      } else if (mergeConfirmOpen) {
        if (!mergeBusy) setMergeConfirmOpen(false);
      } else if (renamingId !== null) {
        setRenamingId(null);
      } else if (splitOpen) {
        setSplitOpen(false);
      } else if (movePanelOpen || selectedFace) {
        setMovePanelOpen(false);
        setSelectedFace(null);
      } else if (helpOpen) {
        setHelpOpen(false);
      } else if (bulkConfirm) {
        setBulkConfirm(null);
      } else if (nameChoice) {
        setNameChoice(null);
        reviewCardRef.current?.focus();
      } else if (reviewOpen) {
        setBulkConfirm(null);
        setReviewOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyCapture, true);
    return () => window.removeEventListener('keydown', onKeyCapture, true);
  }, [lookupConfirm, lookupResult, lookupBusy, mergeConfirmOpen, mergeBusy, renamingId, splitOpen, movePanelOpen, selectedFace, bulkConfirm, helpOpen, reviewOpen, nameChoice]);

  const buildGalleryPath = (targetPage: number) => {
    const params = new URLSearchParams({
      page: String(targetPage),
      page_size: String(pageSize),
      favorites_only: favoritesOnly ? 'true' : 'false',
      named_filter: namedFilter,
      sort_by: sortBy,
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
      restoreScrollIfPending();
    }

    let res: FetchCachedResult<CataloguePage<ActressItem>>;
    try {
      res = await fetchCachedPage(profile, epoch, reqPath, { signal: ac.signal });
    } catch {
      if (ac.signal.aborted || seq !== fetchSeqRef.current) return;
      setGalleryState(cached ? 'stale' : 'error');
      restoreScrollIfPending();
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
    restoreScrollIfPending();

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
      if (seq !== detailSeqRef.current || selectedActressIdRef.current !== id) return;
      setDetail(res);
      restoreScrollIfPending();
    } catch (err: any) {
      if (err?.name === 'AbortError' || seq !== detailSeqRef.current || selectedActressIdRef.current !== id) return;
      setDetailError(err?.message || 'Could not load actress details.');
      restoreScrollIfPending();
    } finally {
      if (seq === detailSeqRef.current) setDetailLoading(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    apiRequest<{ enabled: boolean; has_api_key: boolean; enable_incremental_grouping?: boolean }>('/api/actresses/online-lookup/status')
      .then((st) => {
        if (cancelled) return;
        setLookupStatus(st);
        if (st?.enabled) setLookupPanelOpen(true);
        if (typeof st?.enable_incremental_grouping === 'boolean') {
          setEnableIncrementalGrouping(st.enable_incremental_grouping);
        }
      })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [profile, epoch]);

  useEffect(() => {
    setDetail((prev) => (prev && prev.actress?.id === selectedActressId ? prev : null));
    setDetailError('');
  }, [selectedActressId, profile, epoch]);

  useEffect(() => {
    if (!detail?.videos) return;
    const present = new Set(detail.videos.map((video: { id: number }) => video.id));
    setSelectedVideoIds((prev) => {
      const next = prev.filter((id) => present.has(id));
      return next.length === prev.length ? prev : next;
    });
  }, [detail]);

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
  }, [profile, epoch, page, pageSize, favoritesOnly, namedFilter, sortBy, debouncedSearch, searchPending, refreshToken, galleryRefresh, selectedActressId]);

  const handleToggleFav = async (act: ActressItem) => {
    try {
      await apiRequest(`/api/actresses/${act.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ is_favorite: !act.is_favorite }),
      });
      invalidateProfileCache(profile);
      if (selectedActressIdRef.current === act.id) await loadDetail(act.id);
      else refreshGallery();
    } catch (err: any) {
      if (selectedActressIdRef.current != null && selectedActressIdRef.current !== act.id) return;
      setNotice({ kind: 'error', text: err?.message || 'Could not update favorite status' });
    }
  };

  const handleRenameSubmit = async (id: number) => {
    try {
      await apiRequest(`/api/actresses/${id}`, {
        method: 'PATCH',
        body: JSON.stringify({ name: renameDraft }),
      });
      invalidateProfileCache(profile);
      setRenamingId((cur) => (cur === id ? null : cur));
      if (selectedActressIdRef.current !== id) {
        refreshGallery();
        return;
      }
      await loadDetail(id);
    } catch (err: any) {
      if (selectedActressIdRef.current != null && selectedActressIdRef.current !== id) return;
      setNotice({ kind: 'error', text: err?.message || 'Could not rename actress' });
    }
  };

  const handleSaveNotes = async (id: number) => {
    try {
      await apiRequest(`/api/actresses/${id}`, {
        method: 'PATCH',
        body: JSON.stringify({ notes: notesDraft }),
      });
      invalidateProfileCache(profile);
      if (selectedActressIdRef.current !== id) return;
      setEditingNotes(false);
      await loadDetail(id);
      if (selectedActressIdRef.current !== id) return;
      setNotice({ kind: 'success', text: 'Notes saved.' });
    } catch (err: any) {
      if (selectedActressIdRef.current !== id) return;
      setNotice({ kind: 'error', text: err?.message || 'Could not save notes' });
    }
  };

  const handleAddAlias = async (id: number) => {
    if (!aliasDraft.trim()) return;
    try {
      await apiRequest(`/api/actresses/${id}`, { method: 'PATCH', body: JSON.stringify({ add_alias: aliasDraft.trim() }) });
      invalidateProfileCache(profile);
      if (selectedActressIdRef.current !== id) return;
      setAliasDraft('');
      await loadDetail(id);
    } catch (err: any) {
      if (selectedActressIdRef.current !== id) return;
      setNotice({ kind: 'error', text: err?.message || 'Could not add alias' });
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
    if (mergeSelected.length !== 2 || mergeBusy) return;
    const [winnerId, absorbedId] = mergeSelected;
    setMergeBusy(true);
    setNotice(null);
    try {
      await apiRequest('/api/actresses/merge', {
        method: 'POST',
        body: JSON.stringify({ winner_id: winnerId, absorbed_id: absorbedId }),
      });
      invalidateProfileCache(profile);
      setMergeSelected([]);
      setMergeConfirmOpen(false);
      setNotice({ kind: 'success', text: 'Merged selected actress groups.' });
      refreshGallery();
    } catch (err: any) {
      setNotice({ kind: 'error', text: err?.message || 'Could not merge selected actresses' });
      setMergeConfirmOpen(false);
    } finally {
      setMergeBusy(false);
    }
  };

  const triggerFaceJob = async (endpoint: string, body: Record<string, any> = {}) => {
    if (jobBusy) return;
    setJobBusy(true);
    setNotice(null);
    try {
      const result = await apiRequest<{ paused?: boolean }>(endpoint, { method: 'POST', body: JSON.stringify(body) });
      setNotice({ kind: 'info', text: result?.paused
        ? 'Face Scan queued. Resume the paused queue in Job Status to start scanning.'
        : 'Face job started — monitor progress in Job Status.' });
    } catch (err: any) {
      setNotice({ kind: 'error', text: err?.message || 'Could not start face job' });
    } finally {
      setJobBusy(false);
    }
  };

  const handleRequestOnlineLookup = async (actressId: number) => {
    setLookupResult(null);
    setNotice(null);
    try {
      const conf = await apiRequest('/api/actresses/online-lookup/confirm', {
        method: 'POST',
        body: JSON.stringify({ actress_ids: [actressId] }),
      });
      setLookupConfirm({ ...conf, actress_id: actressId });
    } catch (err: any) {
      setNotice({ kind: 'error', text: err?.message || 'Could not prepare online performer lookup' });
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
      setNotice({ kind: 'error', text: err?.message || 'Online lookup failed' });
      setLookupConfirm(null);
    } finally {
      setLookupBusy(false);
    }
  };

  const renderNoticeBanner = () => {
    if (!notice) return null;
    const cls =
      notice.kind === 'error'
        ? 'panel panel-danger'
        : notice.kind === 'success'
          ? 'panel panel-success'
          : 'panel panel-notice';
    return (
      <div className={cls} role={notice.kind === 'error' ? 'alert' : 'status'} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
        <span>{notice.text}</span>
        <span style={{ display: 'flex', gap: 8 }}>
          {notice.undoHistoryId ? (
            <button
              className="btn-quiet"
              data-testid="undo-review-decision"
              onClick={() => void undoReview(notice.undoHistoryId)}
            >
              Undo
            </button>
          ) : null}
          <button className="btn-quiet" onClick={() => setNotice(null)} aria-label="Dismiss notice">
            <X size={14} />
          </button>
        </span>
      </div>
    );
  };

  const lookupModals = (
    <>
      <AnimatePresence>
      {lookupConfirm && (
        <ModalFrame key="lookup-confirm" onBackdropClick={() => !lookupBusy && setLookupConfirm(null)}>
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
                    <img
                      src={assetUrl(profile, c.crop_asset_rel)}
                      alt={c.current_name}
                      style={{ width: 56, height: 56, borderRadius: 6, objectFit: 'cover', objectPosition: 'center 18%' }}
                    />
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
        </ModalFrame>
      )}
      </AnimatePresence>

      <AnimatePresence>
      {lookupResult && (
        <ModalFrame key="lookup-result" onBackdropClick={() => !lookupBusy && setLookupResult(null)}>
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
                          if (selectedActressIdRef.current === targetId) await loadDetail(targetId);
                          else refreshGallery();
                        } catch (err: any) {
                          setNotice({ kind: 'error', text: err?.message || 'Failed to apply performer name' });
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
        </ModalFrame>
      )}
      </AnimatePresence>
    </>
  );

  useEffect(() => {
    if (selectedActressId === null || !detail || reviewOpen || splitOpen || helpOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.repeat || e.isComposing || e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target instanceof HTMLElement ? e.target : null;
      const tag = target?.tagName?.toUpperCase() || '';
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target?.isContentEditable) return;
      if (movePanelOpen && (e.key === 'Escape')) return;
      const key = e.key.toLowerCase();
      if (key !== 'x' && key !== 'm' && key !== 'n') return;
      e.preventDefault();
      if (flagBusy) return;
      if (key === 'x') {
        if (!selectedFace && selectedVideoIds.length === 0 && !focusedVideoId) {
          setNotice({ kind: 'info', text: 'Select a video or face first.' });
          return;
        }
        void applyFlag('not_this_person');
      } else if (key === 'm') {
        const first = selectedVideoIds[0] || focusedVideoId || detail.videos[0]?.id;
        if (!first) return;
        if (!selectedVideoIds.length && !focusedVideoId) {
          setFocusedVideoId(first);
        }
        const aid = detail.actress.id;
        void apiRequest<{ items: Array<{ actress_id: number; name: string; score: number }> }>(
          `/api/actresses/${aid}/videos/${first}/move-targets`,
        ).then((res) => {
          if (selectedActressIdRef.current !== aid) return;
          setMoveTargets(res.items || []);
          setMovePanelOpen(true);
        }).catch((err: any) => {
          if (selectedActressIdRef.current !== aid) return;
          setNotice({ kind: 'error', text: err?.message || 'Could not rank move targets' });
        });
      } else if (key === 'n') {
        if (!selectedFace && selectedVideoIds.length === 0 && !focusedVideoId) {
          setNotice({ kind: 'info', text: 'Select a video or face first.' });
          return;
        }
        setMovePanelOpen(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selectedActressId, detail, reviewOpen, splitOpen, helpOpen, movePanelOpen, selectedVideoIds, focusedVideoId, selectedFace, newActressName, flagBusy]);

  // ---- Actress Drill-Down View ----
  if (selectedActressId !== null && !detail) {
    return (
      <div className="content-scroll" ref={setScrollNode}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
          <button onClick={() => onSelectActress(null)} data-testid="actress-back-btn" disabled={batchSeparateBusy || separatingVideoId !== null || splitBusy || flagBusy}>
            <ArrowLeft size={14} /> Back to Actresses
          </button>
        </div>
        {detailError ? (
          <div className="panel panel-danger" role="alert" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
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
    const anchorFaces = detail.anchor_faces || [];
    const outlierCount = detail.videos.filter((v) => v.is_outlier).length;
    const visibleVideos = (() => {
      const base = outliersOnly && outlierCount > 0 ? detail.videos.filter((v) => v.is_outlier) : [...detail.videos];
      if (!outlierFirst) return base;
      return base.sort((a, b) => (a.centroid_sim ?? 1) - (b.centroid_sim ?? 1));
    })();
    const notesText = a.notes || '';

    return (
      <div className="content-scroll" ref={setScrollNode}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14, flexWrap: 'wrap', gap: 8 }}>
          <button onClick={() => onSelectActress(null)} data-testid="actress-back-btn" disabled={batchSeparateBusy || separatingVideoId !== null || splitBusy || flagBusy}>
            <ArrowLeft size={14} /> Back to Actresses
          </button>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              data-testid="refresh-actress-thumbnails"
              title="Regenerate face thumbnails for this actress. Locked thumbnails stay in place."
              onClick={() => {
                apiRequest('/api/thumbnails/refresh', {
                  method: 'POST',
                  body: JSON.stringify({ actress_id: a.id, blocking: false }),
                })
                  .then(() => setNotice({
                    kind: 'info',
                    text: `Refreshing thumbnails for ${a.display_name}. Locked thumbnails stay in place. Job Status shows refreshed, locked, and failed.`,
                  }))
                  .catch((err) => setNotice({ kind: 'error', text: err?.message || 'Could not refresh thumbnails' }));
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

        {renderNoticeBanner()}

        <div className="panel actress-detail-header">
          <div className="glass-media-well actress-detail-portrait">
            {a.cover_asset_rel ? (
              <img
                src={assetUrl(profile, a.cover_asset_rel, a.cover_asset_rel)}
                alt={a.display_name}
                decoding="async"
                style={{ width: '100%', height: '100%', objectFit: 'cover', objectPosition: 'center 18%' }}
              />
            ) : (
              <div className="media-placeholder">No portrait</div>
            )}
          </div>

          <div className="actress-detail-meta">
            {/* Identity Section */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 6, flexWrap: 'wrap' }}>
              {renamingId === a.id ? (
                <>
                  <input
                    type="text"
                    value={renameDraft}
                    onChange={(e) => setRenameDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') { e.preventDefault(); void handleRenameSubmit(a.id); }
                      if (e.key === 'Escape') { e.preventDefault(); setRenamingId(null); }
                    }}
                    aria-label="Actress name"
                    autoFocus
                  />
                  <button className="btn-primary" onClick={() => handleRenameSubmit(a.id)}><Check size={13} /> Save</button>
                  <button onClick={() => setRenamingId(null)} aria-label="Cancel rename"><X size={13} /></button>
                </>
              ) : (
                <>
                  <h1 style={{ margin: 0 }}>{a.display_name}</h1>
                  <button onClick={() => { setRenamingId(a.id); setRenameDraft(a.name || ''); }}>
                    <Pencil size={13} /> Rename
                  </button>
                </>
              )}
            </div>

            <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap', color: 'var(--text-secondary)', marginBottom: 10, fontSize: 13 }}>
              <span>{a.video_count} primary {a.video_count === 1 ? 'video' : 'videos'}</span>
              {a.cover_locked && <span className="badge badge-cover">Manual portrait locked</span>}
              {outlierCount > 0 && <span className="badge badge-danger">{outlierCount} potential {outlierCount === 1 ? 'outlier' : 'outliers'}</span>}
              {!a.is_named && <span className="badge">Unnamed group</span>}
            </div>

            {/* Aliases */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center', marginBottom: 10 }}>
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>Aliases:</span>
              {a.aliases.map((al) => (
                <span key={al} className="badge">
                  {al}
                  <button
                    className="btn-quiet"
                    style={{ padding: 0, marginLeft: 4 }}
                    aria-label={`Remove alias ${al}`}
                    onClick={async () => {
                      const actressId = a.id;
                      try {
                        await apiRequest(`/api/actresses/${actressId}`, { method: 'PATCH', body: JSON.stringify({ remove_alias: al }) });
                        invalidateProfileCache(profile);
                        if (selectedActressIdRef.current !== actressId) return;
                        await loadDetail(actressId);
                      } catch (err: any) {
                        if (selectedActressIdRef.current !== actressId) return;
                        setNotice({ kind: 'error', text: err?.message || 'Could not remove alias' });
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
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    void handleAddAlias(a.id);
                  }
                }}
                aria-label="Add alias"
                style={{ width: 140, padding: '4px 8px' }}
              />
              <button onClick={() => void handleAddAlias(a.id)}><Plus size={12} /> Add</button>
            </div>

            {/* Notes */}
            <div style={{ marginBottom: 12 }}>
              {editingNotes ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxWidth: 520 }}>
                  <textarea
                    rows={2}
                    value={notesDraft}
                    onChange={(e) => setNotesDraft(e.target.value)}
                    placeholder="Add notes about this actress…"
                    aria-label="Actress notes"
                    style={{ width: '100%', padding: '6px 8px', fontFamily: 'inherit', fontSize: 12.5, borderRadius: 8 }}
                    onKeyDown={(e) => {
                      if (e.key === 'Escape') { e.preventDefault(); setEditingNotes(false); }
                    }}
                    autoFocus
                  />
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button className="btn-primary" onClick={() => void handleSaveNotes(a.id)}><Check size={12} /> Save notes</button>
                    <button onClick={() => setEditingNotes(false)}>Cancel</button>
                  </div>
                </div>
              ) : (
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', fontSize: 12.5 }}>
                  <span style={{ color: notesText ? 'var(--text-secondary)' : 'var(--text-muted)' }}>
                    {notesText ? notesText : 'No notes yet.'}
                  </span>
                  <button
                    className="btn-quiet"
                    style={{ padding: '2px 6px', fontSize: 12 }}
                    onClick={() => { setNotesDraft(notesText); setEditingNotes(true); }}
                  >
                    <Pencil size={11} /> {notesText ? 'Edit notes' : 'Add notes'}
                  </button>
                </div>
              )}
            </div>

            {/* Face Model & Cleanup Actions */}
            <div className="actress-detail-actions">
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
                    const actressId = a.id;
                    try {
                      const fd = new FormData();
                      fd.append('file', file);
                      await apiRequest(`/api/actresses/${actressId}/reference-face`, { method: 'POST', body: fd });
                      invalidateProfileCache(profile);
                      if (selectedActressIdRef.current !== actressId) return;
                      setNotice({ kind: 'success', text: 'Reference face uploaded and saved.' });
                      await loadDetail(actressId);
                    } catch (err: any) {
                      if (selectedActressIdRef.current !== actressId) return;
                      setNotice({ kind: 'error', text: err?.message || 'Failed to upload reference face' });
                    }
                  }}
                />
              </label>

              <button
                data-testid="split-actress"
                onClick={async () => {
                  const actressId = a.id;
                  setSplitBusy(true);
                  try {
                    const preview = await apiRequest<{ can_split: boolean; clusters: SplitClusterPreview[]; reason?: string | null }>(
                      `/api/actresses/${actressId}/split-preview`,
                    );
                    if (selectedActressIdRef.current !== actressId) return;
                    setSplitPreview(preview);
                    setSplitOpen(true);
                    window.setTimeout(() => {
                      const panel = document.querySelector('[data-testid="split-actress-preview"]');
                      if (panel && typeof panel.scrollIntoView === 'function') {
                        panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
                      }
                    }, 0);
                  } catch (err: any) {
                    if (selectedActressIdRef.current !== actressId) return;
                    setNotice({ kind: 'error', text: err?.message || 'Could not preview actress split' });
                  } finally {
                    setSplitBusy(false);
                  }
                }}
                disabled={splitBusy}
              >
                <Scissors size={13} /> {splitBusy ? 'Checking…' : 'Split actress'}
              </button>
            </div>

            {detail.merge_provenance && detail.merge_provenance.length > 0 && (
              <div data-testid="merge-provenance" style={{ marginTop: 10, fontSize: 12, color: 'var(--text-secondary)' }}>
                Last grouping: {detail.merge_provenance[0].rule.replace(/_/g, ' ')}
                {' · '}score {detail.merge_provenance[0].score.toFixed(3)}
                {' · '}consensus {detail.merge_provenance[0].consensus_sim.toFixed(3)}
              </div>
            )}
          </div>
        </div>

        {/* Face Prototypes & Pinned Anchors Summary */}
        {((Array.isArray(detail.prototypes) && detail.prototypes.length > 0) || anchorFaces.length > 0) && (
          <div className="panel" data-testid="actress-prototypes">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, flexWrap: 'wrap', gap: 8 }}>
              <h3 style={{ margin: 0 }}>Face profiles &amp; anchors</h3>
              <span className="badge" data-testid="anchor-face-count">
                <Pin size={11} /> Pinned anchors: {anchorFaces.length} / {MAX_ANCHOR_FACES}
              </span>
            </div>
            {Array.isArray(detail.prototypes) && detail.prototypes.length > 0 && (
              <div style={{ display: 'flex', gap: 8, overflowX: 'auto', marginBottom: anchorFaces.length > 0 ? 10 : 0 }}>
                {detail.prototypes.map((p) => (
                  <div key={p.proto_index} style={{ textAlign: 'center', flex: '0 0 auto' }}>
                    {p.crop_asset_rel ? (
                      <img
                        src={assetUrl(profile, p.crop_asset_rel)}
                        alt={`Profile ${p.proto_index + 1}`}
                        style={{ width: 64, height: 64, objectFit: 'cover', objectPosition: 'center 18%', borderRadius: 6 }}
                      />
                    ) : (
                      <div style={{ width: 64, height: 64, borderRadius: 6, background: 'var(--bg-surface-muted)' }} />
                    )}
                    <div style={{ fontSize: 11, color: 'var(--text-secondary)' }}>Profile {p.proto_index + 1}</div>
                  </div>
                ))}
              </div>
            )}
            {anchorFaces.length > 0 && (
              <div style={{ display: 'flex', gap: 8, overflowX: 'auto', alignItems: 'center', paddingTop: 4 }}>
                {anchorFaces.map((af) => (
                  <div key={af.id} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4, flex: '0 0 auto' }}>
                    {af.crop_asset_rel ? (
                      <img
                        src={assetUrl(profile, af.crop_asset_rel)}
                        alt={af.pose_hint || 'Pinned anchor'}
                        style={{ width: 52, height: 52, objectFit: 'cover', objectPosition: 'center 18%', borderRadius: 6, border: '2px solid var(--accent-primary)' }}
                      />
                    ) : (
                      <div style={{ width: 52, height: 52, borderRadius: 6, background: 'var(--bg-surface-muted)', border: '2px solid var(--accent-primary)' }} />
                    )}
                    <button
                      className="btn-quiet"
                      disabled={anchorBusy}
                      style={{ padding: '2px 6px', fontSize: 10.5 }}
                      onClick={async () => {
                        const actressId = a.id;
                        setAnchorBusy(true);
                        try {
                          await apiRequest(`/api/actresses/${actressId}/anchors/${af.id}`, { method: 'DELETE' });
                          invalidateProfileCache(profile);
                          if (selectedActressIdRef.current !== actressId) return;
                          await loadDetail(actressId);
                        } catch (err: any) {
                          if (selectedActressIdRef.current !== actressId) return;
                          setNotice({ kind: 'error', text: err?.message || 'Could not remove pinned anchor' });
                        } finally {
                          setAnchorBusy(false);
                        }
                      }}
                    >
                      Unpin
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Portrait Chooser (Scan Crops + Verified Catalogue Thumbnail Faces) */}
        <div className="panel">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
            <h3 style={{ margin: 0 }}>Portrait Chooser (Scan Crops &amp; Verified Catalogue Thumbnails)</h3>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              {anchorFaces.length > 0 && (
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Pinned: {anchorFaces.length} / {MAX_ANCHOR_FACES}
                </span>
              )}
              {a.cover_locked && (
                <button onClick={async () => {
                  const actressId = a.id;
                  try {
                    await apiRequest(`/api/actresses/${actressId}`, { method: 'PATCH', body: JSON.stringify({ reset_cover: true }) });
                    invalidateProfileCache(profile);
                    if (selectedActressIdRef.current !== actressId) return;
                    await loadDetail(actressId);
                  } catch (err: any) {
                    if (selectedActressIdRef.current !== actressId) return;
                    setNotice({ kind: 'error', text: err?.message || 'Could not reset portrait' });
                  }
                }}>Reset to automatic portrait</button>
              )}
            </div>
          </div>
          {detail.portrait_candidates.length === 0 ? (
            <div style={{ color: 'var(--text-muted)', fontSize: 13, padding: '8px 0' }}>
              No portrait candidates available yet. Run a face scan or upload a reference face.
            </div>
          ) : (
            <div style={{ display: 'flex', gap: 8, overflowX: 'auto', paddingBottom: 6 }}>
              {detail.portrait_candidates.map((pc) => {
                const isCover = a.cover_asset_rel === pc.asset_rel;
                return (
                  <div key={pc.asset_rel} style={{ flex: '0 0 98px', display: 'flex', flexDirection: 'column', gap: 4 }}>
                    <button
                      onClick={async () => {
                        const actressId = a.id;
                        try {
                          await apiRequest(`/api/actresses/${actressId}`, {
                            method: 'PATCH',
                            body: JSON.stringify({ cover_asset_rel: pc.asset_rel, cover_source: pc.source }),
                          });
                          invalidateProfileCache(profile);
                          if (selectedActressIdRef.current !== actressId) return;
                          await loadDetail(actressId);
                        } catch (err: any) {
                          if (selectedActressIdRef.current !== actressId) return;
                          setNotice({ kind: 'error', text: err?.message || 'Could not set portrait' });
                        }
                      }}
                      style={{
                        padding: 4,
                        flexDirection: 'column',
                        position: 'relative',
                        borderColor: isCover || pc.pinned ? 'var(--accent-primary)' : 'var(--border-subtle)',
                        borderWidth: isCover || pc.pinned ? 2 : 1,
                      }}
                    >
                      <img
                        src={assetUrl(profile, pc.asset_rel)}
                        alt={pc.source_kind}
                        decoding="async"
                        style={{ width: 88, height: 88, objectFit: 'cover', objectPosition: 'center 18%', borderRadius: 4 }}
                      />
                      <span style={{ display: 'flex', gap: 3, flexWrap: 'wrap', justifyContent: 'center', marginTop: 2 }}>
                        {isCover && <span className="badge badge-cover" style={{ fontSize: 9.5, padding: '1px 5px' }}>Active cover</span>}
                        {pc.pinned && <span className="badge badge-accent" style={{ fontSize: 9.5, padding: '1px 5px' }}>Pinned</span>}
                        {!isCover && !pc.pinned && (
                          <span style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                            {pc.source === 'thumbnail' ? 'Thumbnail' : 'Scan crop'}
                          </span>
                        )}
                      </span>
                    </button>
                    {pc.observation_id ? (
                      <button
                        data-testid={`pin-anchor-${pc.observation_id}`}
                        disabled={anchorBusy}
                        onClick={async () => {
                          const actressId = a.id;
                          setAnchorBusy(true);
                          try {
                            if (pc.pinned && pc.anchor_id) {
                              await apiRequest(`/api/actresses/${actressId}/anchors/${pc.anchor_id}`, { method: 'DELETE' });
                            } else {
                              await apiRequest(`/api/actresses/${actressId}/anchors`, {
                                method: 'POST',
                                body: JSON.stringify({ observation_id: pc.observation_id }),
                              });
                            }
                            invalidateProfileCache(profile);
                            if (selectedActressIdRef.current !== actressId) return;
                            await loadDetail(actressId);
                          } catch (err: any) {
                            if (selectedActressIdRef.current !== actressId) return;
                            setNotice({ kind: 'error', text: err?.message || 'Could not update pinned anchor' });
                          } finally {
                            setAnchorBusy(false);
                          }
                        }}
                      >
                        {pc.pinned ? 'Unpin' : 'Pin anchor'}
                      </button>
                    ) : null}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Videos under this Primary Actress (Side-by-side Face Thumbnail + Sheet Preview Grid Cards) */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
          <h2 style={{ margin: 0 }}>Videos ({visibleVideos.length}{outliersOnly && outlierCount > 0 ? ` of ${detail.videos.length}` : ''})</h2>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <div className="selection-toolbar" role="group" aria-label="Select videos to remove">
              <button
                data-testid="select-all-actress-videos"
                disabled={visibleVideos.length === 0 || batchSeparateBusy}
                onClick={() => {
                  const allIds = visibleVideos.map((v) => v.id);
                  const allSelected = allIds.length > 0 && allIds.every((id) => selectedVideoIds.includes(id));
                  setSelectedVideoIds(allSelected ? [] : allIds);
                  setLastSelectedVideoId(allSelected ? null : (allIds[allIds.length - 1] ?? null));
                }}
              >
                {visibleVideos.length > 0 && visibleVideos.every((v) => selectedVideoIds.includes(v.id)) ? 'Deselect all' : 'Select all'}
              </button>
              {outlierCount > 0 && (
                <button
                  data-testid="select-outlier-actress-videos"
                  disabled={batchSeparateBusy}
                  onClick={() => {
                    const oIds = detail.videos.filter((v) => v.is_outlier).map((v) => v.id);
                    setSelectedVideoIds(oIds);
                    setLastSelectedVideoId(oIds[oIds.length - 1] ?? null);
                  }}
                >
                  Select outliers ({outlierCount})
                </button>
              )}
              {selectedVideoIds.length > 0 && (
                <button
                  className="btn-quiet"
                  disabled={batchSeparateBusy}
                  onClick={() => {
                    setSelectedVideoIds([]);
                    setLastSelectedVideoId(null);
                  }}
                >
                  Clear
                </button>
              )}
            </div>
            {outlierCount > 0 && (
              <button
                className={outliersOnly ? 'btn-primary' : ''}
                onClick={() => setOutliersOnly((prev) => {
                  const next = !prev;
                  if (next) {
                    const outlierIds = new Set(detail.videos.filter((v) => v.is_outlier).map((v) => v.id));
                    setSelectedVideoIds((ids) => ids.filter((id) => outlierIds.has(id)));
                  }
                  return next;
                })}
                data-testid="toggle-outliers-only"
              >
                <AlertTriangle size={13} /> Outliers only ({outlierCount})
              </button>
            )}
            <button
              className={outlierFirst ? 'btn-primary' : ''}
              data-testid="toggle-outlier-first"
              onClick={() => setOutlierFirst((prev) => !prev)}
            >
              {outlierFirst ? 'Least similar first' : 'Sort least similar first'}
            </button>
          </div>
        </div>

        {learningNotice && (
          <div
            className="panel"
            data-testid="learning-notice-banner"
            style={{
              marginBottom: 12,
              padding: '10px 14px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 12,
              flexWrap: 'wrap',
              borderColor: 'var(--accent-primary)',
            }}
          >
            <div style={{ fontSize: 13, color: 'var(--text-primary)' }}>
              <strong>{learningNotice.message}</strong>
            </div>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              <button
                className="btn-primary"
                data-testid="run-auto-group-after-remove"
                disabled={jobBusy}
                onClick={() => void triggerFaceJob('/api/faces/auto-group')}
              >
                <Sparkles size={13} /> Run Auto Grouping
              </button>
              <button className="btn-quiet" onClick={() => setLearningNotice(null)} aria-label="Dismiss learning notice">
                <X size={14} />
              </button>
            </div>
          </div>
        )}

        <div className="video-grid">
          {visibleVideos.map((v) => {
            const isSelected = selectedVideoIds.includes(v.id);
            const toggleVideoSelect = (shiftKey: boolean) => {
              if (shiftKey && lastSelectedVideoId !== null) {
                const startIdx = visibleVideos.findIndex((item) => item.id === lastSelectedVideoId);
                const endIdx = visibleVideos.findIndex((item) => item.id === v.id);
                if (startIdx >= 0 && endIdx >= 0) {
                  const [lo, hi] = startIdx < endIdx ? [startIdx, endIdx] : [endIdx, startIdx];
                  const rangeIds = visibleVideos.slice(lo, hi + 1).map((item) => item.id);
                  setSelectedVideoIds((prev) => Array.from(new Set([...prev, ...rangeIds])));
                  setLastSelectedVideoId(v.id);
                  return;
                }
              }
              setSelectedVideoIds((prev) => (prev.includes(v.id) ? prev.filter((id) => id !== v.id) : [...prev, v.id]));
              setLastSelectedVideoId(v.id);
            };
            return (
              <article key={v.id} className={`video-card${isSelected ? ' is-selected' : ''}`}>
                <div className="video-card-media">
                  <button
                    type="button"
                    className={`video-select-check${isSelected ? ' is-selected' : ''}`}
                    data-testid={`select-actress-video-${v.id}`}
                    aria-label={isSelected ? `Deselect ${v.title}` : `Select ${v.title}`}
                    aria-pressed={isSelected}
                    disabled={batchSeparateBusy}
                    onClick={(e) => {
                      e.stopPropagation();
                      toggleVideoSelect(e.shiftKey);
                    }}
                  >
                    {isSelected && <Check size={12} />}
                  </button>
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
                        const sheetSession = `${profile}:${epoch}`;
                        openSheetViewerNative(v.id, v.title, profile, epoch)
                          .then((opened) => {
                            if (sessionKeyRef.current !== sheetSession) return;
                            if (!opened) {
                              if (onOpenSheetInline) onOpenSheetInline(v.id, v.title);
                              else onOpenVideo(v.id);
                            }
                          })
                          .catch(() => {
                            if (sessionKeyRef.current !== sheetSession) return;
                            if (onOpenSheetInline) onOpenSheetInline(v.id, v.title);
                            else onOpenVideo(v.id);
                          });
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
                  {(v.group_rule_label || v.matched_crop) && (
                    <div className="video-group-why" data-testid={`group-why-${v.id}`}>
                      {v.group_rule_label || 'Assigned to this actress'}
                      {typeof v.match_score === 'number' ? ` · ${v.match_score.toFixed(2)}` : ''}
                      {v.matched_crop ? (
                        <img src={assetUrl(profile, v.matched_crop)} alt="" className="video-matched-face" />
                      ) : null}
                    </div>
                  )}
                  {(v.faces || []).length > 0 && (
                    <div className="video-face-row" data-testid={`video-faces-${v.id}`}>
                      {(v.faces || []).map((face) => {
                        const ownedByThis = face.actress_id == null || face.actress_id === a.id;
                        return (
                          <button
                            type="button"
                            key={face.observation_id}
                            className={`review-crop-btn${selectedFace?.observationId === face.observation_id ? ' is-active' : ''}`}
                            data-testid={`face-crop-${face.observation_id}`}
                            title={ownedByThis ? 'Flag this face' : 'Assigned to another actress'}
                            disabled={!ownedByThis}
                            style={ownedByThis ? undefined : { opacity: 0.45, cursor: 'default' }}
                            onClick={(e) => {
                              e.stopPropagation();
                              if (!ownedByThis) return;
                              setSelectedFace({ videoId: v.id, observationId: face.observation_id });
                              setFocusedVideoId(v.id);
                              setMoveTargets([]);
                              setMovePanelOpen(true);
                              const aid = a.id;
                              const observationId = face.observation_id;
                              void apiRequest<{ items: Array<{ actress_id: number; name: string; score: number }> }>(
                                `/api/actresses/${aid}/videos/${v.id}/move-targets`,
                              ).then((res) => {
                                if (selectedActressIdRef.current !== aid) return;
                                if (selectedFaceRef.current?.observationId !== observationId) return;
                                setMoveTargets(res.items || []);
                              }).catch(() => {});
                            }}
                          >
                            <img src={assetUrl(profile, face.crop_asset_rel)} alt="" />
                          </button>
                        );
                      })}
                    </div>
                  )}
                  <button
                    className={v.is_outlier ? 'btn-danger' : 'btn-quiet'}
                    style={{ fontSize: 11.5, padding: '3px 8px', alignSelf: 'flex-start', marginTop: 4 }}
                    data-testid={`separate-video-${v.id}`}
                    disabled={separatingVideoId !== null || batchSeparateBusy}
                    onClick={async (e) => {
                      e.stopPropagation();
                      const actressId = a.id;
                      setSeparatingVideoId(v.id);
                      try {
                        await apiRequest(`/api/actresses/${actressId}/videos/${v.id}/separate`, { method: 'POST' });
                        invalidateProfileCache(profile);
                        if (selectedActressIdRef.current !== actressId) return;
                        setSelectedVideoIds((prev) => prev.filter((id) => id !== v.id));
                        await loadDetail(actressId);
                        if (selectedActressIdRef.current !== actressId) return;
                        setLearningNotice({
                          count: 1,
                          message: 'Removed 1 video from this actress. The separation is saved. Run Auto Grouping to check for a better match.',
                        });
                        setNotice({ kind: 'success', text: 'Video removed from this actress and saved for Auto Grouping learning.' });
                      } catch (err: any) {
                        if (selectedActressIdRef.current !== actressId) return;
                        setNotice({ kind: 'error', text: err?.message || 'Could not separate video' });
                      } finally {
                        setSeparatingVideoId(null);
                      }
                    }}
                  >
                    {separatingVideoId === v.id ? 'Removing…' : 'Not this person'}
                  </button>
                </div>
              </article>
            );
          })}
        </div>

        {selectedVideoIds.length > 0 && (
          <div className="batch-action-bar" data-testid="actress-batch-action-bar">
            <strong>{selectedVideoIds.length} {selectedVideoIds.length === 1 ? 'video' : 'videos'} selected</strong>
            <button
              className="btn-danger"
              data-testid="batch-remove-from-actress"
              disabled={batchSeparateBusy || separatingVideoId !== null}
              onClick={async () => {
                if (batchSeparateBusyRef.current) return;
                batchSeparateBusyRef.current = true;
                setBatchSeparateBusy(true);
                const toRemove = [...selectedVideoIds];
                const actressId = a.id;
                try {
                  const res = await apiRequest<{ removed_count?: number }>(`/api/actresses/${actressId}/videos/separate-batch`, {
                    method: 'POST',
                    body: JSON.stringify({ video_ids: toRemove }),
                  });
                  const count = Number(res?.removed_count ?? toRemove.length);
                  invalidateProfileCache(profile);
                  if (selectedActressIdRef.current !== actressId) return;
                  setSelectedVideoIds([]);
                  setLastSelectedVideoId(null);
                  await loadDetail(actressId);
                  if (selectedActressIdRef.current !== actressId) return;
                  setLearningNotice({
                    count,
                    message: `Removed ${count} ${count === 1 ? 'video' : 'videos'} from this actress. The separations are saved. Run Auto Grouping to check for better matches.`,
                  });
                  setNotice({
                    kind: 'success',
                    text: `Removed ${count} ${count === 1 ? 'video' : 'videos'} from this actress and saved feedback for learning.`,
                  });
                } catch (err: any) {
                  if (selectedActressIdRef.current !== actressId) return;
                  setNotice({ kind: 'error', text: err?.message || 'Could not remove selected videos' });
                } finally {
                  batchSeparateBusyRef.current = false;
                  setBatchSeparateBusy(false);
                }
              }}
            >
              {batchSeparateBusy ? 'Removing…' : 'Not this person'}
            </button>
            <button
              data-testid="batch-move-videos"
              disabled={flagBusy || batchSeparateBusy}
              onClick={async () => {
                const first = selectedVideoIds[0];
                if (!first) return;
                const actressId = a.id;
                try {
                  const res = await apiRequest<{ items: Array<{ actress_id: number; name: string; score: number }> }>(
                    `/api/actresses/${actressId}/videos/${first}/move-targets`,
                  );
                  if (selectedActressIdRef.current !== actressId) return;
                  setMoveTargets(res.items || []);
                  setMovePanelOpen(true);
                } catch (err: any) {
                  if (selectedActressIdRef.current !== actressId) return;
                  setNotice({ kind: 'error', text: err?.message || 'Could not rank move targets' });
                }
              }}
            >
              Move to…
            </button>
            <button
              data-testid="batch-new-actress"
              disabled={flagBusy || batchSeparateBusy}
              onClick={() => setMovePanelOpen(true)}
            >
              Make new actress
            </button>
            <button
              disabled={batchSeparateBusy}
              onClick={() => {
                setSelectedVideoIds([]);
                setLastSelectedVideoId(null);
              }}
            >
              Clear
            </button>
          </div>
        )}

        {(movePanelOpen || selectedFace) && (
          <div className="panel flag-panel" data-testid="actress-flag-panel">
            <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
              <strong>{selectedFace ? 'Flag this face' : 'Move or split selected videos'}</strong>
              <button className="btn-quiet" onClick={() => { setMovePanelOpen(false); setSelectedFace(null); }} aria-label="Close flag panel"><X size={14} /></button>
            </div>
            {moveTargets.length > 0 && (
              <div className="flag-target-list">
                {moveTargets.map((target) => (
                  <button
                    key={target.actress_id}
                    data-testid={`move-target-${target.actress_id}`}
                    disabled={flagBusy}
                    onClick={() => void applyFlag(selectedFace ? 'move' : 'move', target.actress_id)}
                  >
                    {target.name} · {target.score.toFixed(2)}
                  </button>
                ))}
              </div>
            )}
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 8 }}>
              <input
                value={newActressName}
                onChange={(e) => setNewActressName(e.target.value)}
                placeholder="New actress name (optional)"
                aria-label="New actress name"
              />
              <button data-testid="flag-not-this-person" disabled={flagBusy} onClick={() => void applyFlag('not_this_person')}>
                Not this person
              </button>
              <button data-testid="flag-new-actress" disabled={flagBusy} onClick={() => void applyFlag('new_actress')}>
                Make new actress
              </button>
            </div>
          </div>
        )}

        {alsoLikelyWrong.length > 0 && (
          <div className="panel" data-testid="also-likely-wrong-panel">
            <strong>Also likely wrong</strong>
            <p style={{ color: 'var(--text-secondary)', fontSize: 12.5 }}>These videos share the same face or grouping rule.</p>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              {alsoLikelyWrong.map((item) => (
                <button
                  key={item.video_id}
                  data-testid={`also-wrong-${item.video_id}`}
                  onClick={() => setSelectedVideoIds((prev) => prev.includes(item.video_id) ? prev : [...prev, item.video_id])}
                >
                  {item.title} · {item.score.toFixed(2)}
                </button>
              ))}
            </div>
          </div>
        )}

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
                  vHotpot found {splitPreview.clusters.length} face groups. The largest anchored group stays on this actress.
                </p>
                {splitPreview.clusters.map((cluster, idx) => (
                  <div key={idx} className="glass-well" style={{ marginBottom: 8, padding: 10 }}>
                    <strong>{cluster.label}</strong>
                    <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                      {cluster.video_count} {cluster.video_count === 1 ? 'video' : 'videos'} · intra similarity {cluster.intra_similarity.toFixed(3)}
                    </div>
                    <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
                      {cluster.sample_crops.map((crop) => (
                        <img
                          key={crop}
                          src={assetUrl(profile, crop)}
                          alt=""
                          style={{ width: 48, height: 48, objectFit: 'cover', objectPosition: 'center 18%', borderRadius: 4 }}
                        />
                      ))}
                    </div>
                  </div>
                ))}
                <div style={{ display: 'flex', gap: 8 }}>
                  <button
                    className="btn-primary"
                    data-testid="confirm-split-actress"
                    disabled={splitBusy}
                    onClick={async () => {
                      setSplitBusy(true);
                      try {
                        const actressId = a.id;
                        await apiRequest(`/api/actresses/${actressId}/split`, {
                          method: 'POST',
                          body: JSON.stringify({ clusters: splitPreview.clusters, write_exclusions: true }),
                        });
                        invalidateProfileCache(profile);
                        if (selectedActressIdRef.current !== actressId) return;
                        setSplitOpen(false);
                        await loadDetail(actressId);
                        if (selectedActressIdRef.current !== actressId) return;
                        setNotice({ kind: 'success', text: 'Actress split into separate groups.' });
                      } catch (err: any) {
                        setNotice({ kind: 'error', text: err?.message || 'Could not split actress' });
                      } finally {
                        setSplitBusy(false);
                      }
                    }}
                  >
                    {splitBusy ? 'Splitting…' : 'Confirm split'}
                  </button>
                  <button disabled={splitBusy} onClick={() => setSplitOpen(false)}>Cancel</button>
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
  const keepItem = mergeSelected.length >= 1 ? items.find((x) => x.id === mergeSelected[0]) : undefined;
  const absorbItem = mergeSelected.length === 2 ? items.find((x) => x.id === mergeSelected[1]) : undefined;

  return (
    <div className="content-scroll" ref={setScrollNode}>
      <div className="actress-gallery-header">
        <div>
          <h1>Actresses</h1>
          <div style={{ color: 'var(--text-secondary)', fontSize: 13 }}>
            {showGallery && `${total} named and unnamed face groups · `}
            Face Scan finds faces, then Auto Grouping builds these cards. Re-run Auto Grouping after you correct a group.
          </div>
        </div>
        <div className="actress-toolbar-groups">
          {/* Group 1: Face Scan */}
          <div className="actress-toolbar-group" role="group" aria-label="Face scan actions">
            <button
              className="btn-primary"
              disabled={jobBusy}
              title="Detect faces on videos that are new or changed, then Auto Group. Folder Scan must already have ingested the files."
              onClick={() => void triggerFaceJob('/api/faces/scan-new')}
            >
              <ScanFace size={14} /> Scan new videos for faces
            </button>
            <select
              value={scanFolderId}
              onChange={(e) => setScanFolderId(e.target.value)}
              aria-label="Folder to scan for faces"
            >
              <option value="">All folders</option>
              {sources.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
            </select>
            <button
              disabled={jobBusy}
              title={scanFolderId ? 'Rescan every video in the chosen folder.' : 'Rescan every video in this profile, then run full grouping.'}
              onClick={() => void triggerFaceJob('/api/faces/scan-folder', scanFolderId ? { source_id: Number(scanFolderId) } : {})}
            >
              {scanFolderId ? 'Rescan faces in folder' : 'Rescan faces in all folders'}
            </button>
          </div>

          {/* Group 2: Grouping & Review */}
          <div className="actress-toolbar-group" role="group" aria-label="Grouping and review actions">
            <button
              disabled={jobBusy}
              onClick={() => void triggerFaceJob(enableIncrementalGrouping ? '/api/faces/auto-group-incremental' : '/api/faces/auto-group')}
              title={enableIncrementalGrouping
                ? 'Match new saved faces onto existing groups. Does not re-detect faces.'
                : 'Regroup saved faces across the catalogue. Does not re-detect faces. Use after naming, pinning, or review.'}
            >
              <Sparkles size={14} /> Auto-group saved faces
              <span className="badge actress-group-pill">
                {enableIncrementalGrouping ? 'Incremental' : 'Full'}
              </span>
            </button>
            <button
              data-testid="review-suggested-merges"
              className={pendingTotal > 0 ? 'btn-accent-pill' : ''}
              disabled={resolveBusy}
              aria-expanded={reviewOpen}
              onClick={() => {
                if (reviewOpen) {
                  setReviewOpen(false);
                  return;
                }
                setReviewLoading(true);
                if (showSkipped || reviewPage !== 1 || !pendingTotal) setSuggested([]);
                setShowSkipped(!pendingTotal && skippedTotal > 0);
                setReviewPage(1);
                setReviewIndex(0);
                setReviewStats({ reviewed: 0, merged: 0, different: 0, skipped: 0 });
                setReviewOpen(true);
                void loadReviewMeta();
              }}
            >
              {reviewOpen ? 'Hide matches' : `Review close matches${pendingTotal ? ` (${pendingTotal})` : skippedTotal ? ` (${skippedTotal} skipped)` : ''}`}
            </button>
            <button
              data-testid="help-auto-grouping"
              className={helpOpen ? 'btn-accent-pill' : ''}
              onClick={() => setHelpOpen((open) => !open)}
            >
              Help Auto Grouping
            </button>
          </div>
        </div>
      </div>

      <LibraryPipelineGuide profile={profile} epoch={epoch} refreshToken={refreshToken} compact />

      {renderNoticeBanner()}

      {reviewOpen && (
        <div className="panel close-match-review" data-testid="suggested-merge-review" aria-busy={resolveBusy || reviewLoading}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, flexWrap: 'wrap', gap: 8 }}>
            <h2 style={{ margin: 0 }}>Review close matches</h2>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              {reviewStats.reviewed > 0 && (
                <span className="badge" data-testid="review-session-stats">
                  {reviewStats.reviewed} reviewed · {reviewStats.merged} merged · {reviewStats.different} different · {reviewStats.skipped} skipped
                </span>
              )}
              <button className="btn-quiet" data-testid="review-history-toggle" onClick={() => { setHistoryOpen((v) => !v); void loadReviewMeta(); }}>History</button>
              <button className="btn-quiet" onClick={() => setReviewOpen(false)} aria-label="Close review"><X size={16} /></button>
            </div>
          </div>
          <div className="review-queues">
            <div className="segmented-glass" role="group" aria-label="Review queue">
              {[false, true].map((skipped) => (
                <button key={String(skipped)} disabled={reviewLoading || resolveBusy}
                  aria-pressed={showSkipped === skipped} className={showSkipped === skipped ? 'is-active' : ''}
                  onClick={() => switchReviewPage(skipped)}>
                  {skipped ? `Skipped (${skippedTotal})` : `Pending (${pendingTotal})`}
                </button>
              ))}
            </div>
            <span>{showSkipped ? 'Skipped pairs stay out of training until you decide.' : 'Same merges the cards immediately. Different keeps them apart.'}</span>
          </div>
          {learningStats && (
            <div className="review-stats-line" data-testid="review-learning-stats">
              <span>{learningStats.label_counter_text}</span>
              <span>{learningStats.wrong_merge_corrections_this_week} wrong-merge corrections this week</span>
              <span>{learningStats.videos_auto_assigned} auto-assigned · {learningStats.videos_corrected} corrected</span>
            </div>
          )}
          <div className="review-bulk-row">
            <button data-testid="bulk-accept-same" disabled={resolveBusy || reviewLoading} onClick={() => setBulkConfirm('same_person')}>Accept clearly same</button>
            <button data-testid="bulk-accept-different" disabled={resolveBusy || reviewLoading} onClick={() => setBulkConfirm('different')}>Accept clearly different</button>
          </div>
          {bulkConfirm && (
            <div className="panel" data-testid="bulk-confirm-dialog" role="dialog" aria-label="Confirm bulk review">
              <p>Apply {bulkConfirm === 'same_person' ? 'Same person' : 'Different people'} to every clearly matching pair on this page? Stale revisions will be rejected.</p>
              <button className="btn-primary" onClick={() => void bulkResolveClearPairs(bulkConfirm)}>Confirm</button>
              <button onClick={() => setBulkConfirm(null)}>Cancel</button>
            </div>
          )}
          {historyOpen && (
            <div className="panel" data-testid="review-history-list">
              <strong>Review history</strong>
              {reviewHistory.length === 0 ? <p>No decisions recorded yet.</p> : reviewHistory.map((item) => (
                <div key={item.id} className="review-history-row">
                  <span>{item.kind} · #{item.id}</span>
                  {!item.reversed && (
                    <button data-testid={`undo-history-${item.id}`} onClick={() => void undoReview(item.id)}>Reverse</button>
                  )}
                </div>
              ))}
            </div>
          )}
          {reviewLoading && !suggested.length ? <p role="status">Loading close matches…</p> : reviewError ? (
            <div role="alert">{reviewError} <button disabled={reviewLoading} onClick={() => setReviewRefresh((n) => n + 1)}>Reload matches</button></div>
          ) : suggested.length === 0 ? (
            showSkipped ? (
              <p>No skipped pairs. Choose Pending to review new matches.</p>
            ) : reviewStats.reviewed > 0 ? (
              <div className="glass-well" data-testid="review-complete-summary" style={{ padding: 14, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
                <div>
                  <strong>{skippedTotal ? 'No pending pairs' : 'All close matches reviewed'}</strong>
                  <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 2 }}>
                    {reviewStats.merged} merged · {reviewStats.different} marked different · {reviewStats.skipped} skipped.
                  </div>
                </div>
                {reviewStats.merged + reviewStats.different > 0 && <button
                  className="btn-primary"
                  data-testid="review-complete-run-auto-group"
                  disabled={jobBusy}
                  onClick={() => void triggerFaceJob('/api/faces/auto-group')}
                >
                  <Sparkles size={13} /> Run Auto Grouping
                </button>}
              </div>
            ) : (
              <p>{skippedTotal ? 'Open Skipped to revisit pairs you set aside.' : 'No close matches are waiting. Run Auto-group saved faces to refresh this list.'}</p>
            )
          ) : (
            (() => {
              const clampedIdx = Math.min(reviewIndex, suggested.length - 1);
              const pair = suggested[clampedIdx];
              return (
                <div
                  ref={reviewCardRef}
                  tabIndex={0}
                  data-testid="suggested-merge-card"
                  style={{ outline: 'none' }}
                >
                  <div style={{ color: 'var(--text-secondary)', fontSize: 12.5, marginBottom: 8 }}>
                    <div className="review-position" aria-live="polite">
                      <strong>{reviewTotal} remaining</strong>
                      <span>Pair {clampedIdx + 1} of {suggested.length}{reviewPages > 1 ? ` · Page ${reviewPage} of ${reviewPages}` : ''}</span>
                      <span>{humanizeMergeReason(pair.reason, pair.reason_label)}</span>
                      <span title="Similarity score, not a probability">Similarity {pair.score.toFixed(3)}</span>
                      {(resolveBusy || reviewLoading) && <span role="status">{resolveBusy ? 'Saving…' : 'Refreshing…'}</span>}
                    </div>
                  </div>
                  <div className="review-comparison">
                    {(['a', 'b'] as const).map((side) => (
                      <ReviewSide key={`${profile}-${epoch}-${pair.id}-${pair.revision}-${side}-${pair[`actress_${side}`]}`}
                        pair={pair} side={side} profile={profile} onInspect={onSelectActress} onOpenVideo={onOpenVideo} />
                    ))}
                  </div>
                  {(pair.compare_pairs || []).length > 0 && (
                    <div className="review-pose-compare" data-testid="review-pose-compare">
                      {(pair.compare_pairs || []).map((row, index) => (
                        <div key={`${pair.id}-pose-${index}`} className="review-pose-row">
                          {row.crop_a ? <img src={assetUrl(profile, row.crop_a)} alt="" /> : <span />}
                          {row.crop_b ? <img src={assetUrl(profile, row.crop_b)} alt="" /> : <span />}
                        </div>
                      ))}
                    </div>
                  )}
                  {nameChoice === pair ? (
                    <div className="review-name-warning" role="group" aria-label="Choose primary name">
                      <strong>Which name should the merged card keep?</strong> The other name becomes an alias.
                      <div className="review-decisions">
                        {(['a', 'b'] as const).map((side) => (
                          <button key={side} disabled={reviewLoading || resolveBusy}
                            onClick={() => void resolveSuggestedPair(pair, 'same_person', pair[`actress_${side}`])}>
                            Keep {pair[`name_${side}`]}
                          </button>
                        ))}
                        <button autoFocus onClick={() => { setNameChoice(null); reviewCardRef.current?.focus(); }}>Cancel</button>
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="review-decisions">
                        <button className="btn-primary" disabled={reviewLoading || resolveBusy} onClick={() => void resolveSuggestedPair(pair, 'same_person')}>Same person</button>
                        <button disabled={reviewLoading || resolveBusy} onClick={() => void resolveSuggestedPair(pair, 'different')}>Different people</button>
                        <button disabled={reviewLoading || resolveBusy} onClick={() => void openPartlySame(pair)}>Partly the same</button>
                        {showSkipped ? (
                          <button disabled={reviewLoading || resolveBusy} onClick={() => void resolveSuggestedPair(pair, 'restore')}>Return to pending</button>
                        ) : (
                          <button title="Park this pair for later without training" disabled={reviewLoading || resolveBusy} onClick={() => void resolveSuggestedPair(pair, 'skip')}>Not sure</button>
                        )}
                        <button disabled={reviewLoading || resolveBusy || (clampedIdx <= 0 && reviewPage === 1)} onClick={() => moveReview(-1)}>Previous</button>
                        <button disabled={reviewLoading || resolveBusy || (clampedIdx >= suggested.length - 1 && reviewPage >= reviewPages)} onClick={() => moveReview(1)}>Next</button>
                      </div>
                      <div className="review-action-help">
                        <span><kbd>S</kbd> Merge cards · <kbd>D</kbd> Keep separate{!showSkipped && <> · <kbd>K</kbd> Review later</>}</span>
                        <span>Arrow keys move without deciding. Esc closes review.</span>
                      </div>
                    </>
                  )}
                </div>
              );
            })()
          )}
        </div>
      )}

      {helpOpen && (
        <div className="panel" data-testid="help-auto-grouping-panel">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <h2 style={{ margin: 0 }}>Help Auto Grouping</h2>
            <button className="btn-quiet" onClick={() => setHelpOpen(false)} aria-label="Close grouping help"><X size={16} /></button>
          </div>
          <p style={{ color: 'var(--text-secondary)', marginTop: 0, fontSize: 13 }}>
            Run Auto Grouping after correcting cards or pinning faces. With learning enabled, it checks new feedback
            before using it. Lookalike labels are reserved for threshold calibration in AI Settings.
          </p>
          <div className="help-grouping-grid">
            <div><strong>Name a group</strong> so two different named people cannot merge.</div>
            <div><strong>Pin up to 5 anchors</strong> on a named card. Clear frontal crops weigh more than weak poses.</div>
            <div><strong>Upload a reference face</strong> when the scan never captured a clean portrait.</div>
            <div><strong>Not this person</strong> on a video ejects a wrong credit and blocks that mix later.</div>
            <div><strong>Review close matches</strong> when two cards look alike but the automatic merge is unclear.</div>
            <div><strong>Teach lookalike pairs</strong> below without changing cards. Same / Different labels help threshold calibration.</div>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 12 }}>
            <button
              data-testid="teach-grouping-load"
              disabled={teachBusy}
              onClick={async () => {
                setTeachBusy(true);
                setTeachNotice('');
                try {
                  const res = await apiRequest<{ pairs: TeachPair[] }>('/api/grouping/calibration/pairs?include_named=true');
                  const loaded = res.pairs || [];
                  setTeachPairs(loaded);
                  setTeachIndex(0);
                  setTeachNotice(loaded.length ? '' : 'No unlabeled lookalike pairs are available yet. Run Face Scan first.');
                } catch (err: any) {
                  setTeachNotice(err?.message || 'Could not load lookalike pairs.');
                } finally {
                  setTeachBusy(false);
                }
              }}
            >
              Load lookalike pairs
            </button>
            <button
              data-testid="teach-grouping-retrain"
              disabled={teachBusy}
              onClick={async () => {
                setTeachBusy(true);
                try {
                  const res = await apiRequest<any>('/api/grouping/adapter/retrain', { method: 'POST' });
                  const adapter = res.adapter || {};
                  setAdapterNote(adapter.active ? `Adapter active v${adapter.version || 1}` : (adapter.reason || 'Adapter not trained yet'));
                  setTeachNotice(adapter.active ? 'Validated weights are ready for Auto Grouping.' : 'Training finished without activating new weights.');
                } catch (err: any) {
                  setTeachNotice(err?.message || 'Could not retrain the grouping adapter.');
                } finally {
                  setTeachBusy(false);
                }
              }}
            >
              Retrain from my labels
            </button>
            <button
              disabled={jobBusy || teachBusy}
              onClick={() => void triggerFaceJob('/api/faces/auto-group')}
            >
              Re-run Auto Grouping
            </button>
          </div>
          {adapterNote && <div style={{ marginTop: 8, fontSize: 12.5 }}>{adapterNote}</div>}
          {teachPairs[teachIndex] && (
            <div data-testid="teach-grouping-pair" style={{ marginTop: 12 }}>
              <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
                Pair {teachIndex + 1} of {teachPairs.length} · match {teachPairs[teachIndex].score}
                {' · '}{teachPairs[teachIndex].name_a || teachPairs[teachIndex].filename_a}
                {' vs '}{teachPairs[teachIndex].name_b || teachPairs[teachIndex].filename_b}
              </div>
              <div style={{ display: 'flex', gap: 12, marginTop: 8 }}>
                {teachPairs[teachIndex].crop_a && (
                  <img src={assetUrl(profile, teachPairs[teachIndex].crop_a!)} alt={teachPairs[teachIndex].filename_a} style={{ width: 80, height: 80, objectFit: 'cover', borderRadius: 8 }} />
                )}
                {teachPairs[teachIndex].crop_b && (
                  <img src={assetUrl(profile, teachPairs[teachIndex].crop_b!)} alt={teachPairs[teachIndex].filename_b} style={{ width: 80, height: 80, objectFit: 'cover', borderRadius: 8 }} />
                )}
              </div>
              <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                {(['same', 'different', 'skip'] as const).map((label) => (
                  <button
                    key={label}
                    disabled={teachBusy}
                    onClick={async () => {
                      const pair = teachPairs[teachIndex];
                      setTeachBusy(true);
                      try {
                        await apiRequest('/api/grouping/calibration/label', {
                          method: 'POST',
                          body: JSON.stringify({
                            video_a: pair.video_a,
                            video_b: pair.video_b,
                            actress_a: pair.actress_a,
                            actress_b: pair.actress_b,
                            score: pair.score,
                            crop_a: pair.crop_a,
                            crop_b: pair.crop_b,
                            label,
                          }),
                        });
                        const nextIdx = teachIndex + 1;
                        setTeachIndex(nextIdx);
                        setTeachNotice(nextIdx >= teachPairs.length
                          ? 'All loaded pairs labeled. Retrain from my labels, then re-run Auto Grouping. Threshold sweep stays in AI Settings.'
                          : '');
                      } catch (err: any) {
                        setTeachNotice(err?.message || 'Could not save this label.');
                      } finally {
                        setTeachBusy(false);
                      }
                    }}
                  >
                    {label === 'same' ? 'Same person' : label === 'different' ? 'Different people' : 'Not sure'}
                  </button>
                ))}
              </div>
            </div>
          )}
          {teachNotice && <div data-testid="teach-grouping-notice" style={{ marginTop: 8, fontSize: 12.5 }}>{teachNotice}</div>}
        </div>
      )}

      {/* Filter & Merge Bar */}
      <div className="panel" style={{ display: 'flex', flexDirection: 'column', gap: 10, padding: '10px 14px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <input
              type="search"
              placeholder="Filter actresses or aliases…"
              aria-label="Filter actresses or aliases"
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
            <select
              value={namedFilter}
              onChange={(e) => { setNamedFilter(e.target.value as ActressNamedFilter); onPageChange(1); }}
              aria-label="Filter by named status"
            >
              <option value="all">All groups</option>
              <option value="named">Named only</option>
              <option value="unnamed">Unnamed only</option>
            </select>
            <select
              value={sortBy}
              onChange={(e) => setAndPersistSortBy(e.target.value as ActressSortBy)}
              aria-label="Sort actresses"
            >
              <option value="videos">Most videos</option>
              <option value="name">Name (A–Z)</option>
              <option value="recent">Recently updated</option>
            </select>
            <SegmentedGlass role="group" aria-label="Actresses layout mode" data-testid="actress-view-mode-switch">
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
            </SegmentedGlass>
          </div>

          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            {mergeSelected.length > 0 && (
              <>
                <button
                  className="btn-primary"
                  disabled={mergeSelected.length !== 2 || mergeBusy}
                  onClick={() => setMergeConfirmOpen(true)}
                >
                  <Merge size={14} /> Merge selected ({mergeSelected.length}/2)
                </button>
                <button onClick={() => setMergeSelected([])}>Clear</button>
              </>
            )}
            <button
              className={lookupPanelOpen ? 'btn-accent-pill' : ''}
              onClick={() => setLookupPanelOpen((open) => !open)}
              aria-expanded={lookupPanelOpen}
            >
              <Globe size={13} /> Online performer search{lookupStatus?.enabled ? ' (On)' : ''}
            </button>
          </div>
        </div>

        {/* Collapsible Online Performer Search Drawer */}
        {lookupPanelOpen && (
          <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap', paddingTop: 8, borderTop: '1px solid var(--border-subtle)' }}>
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
                    setNotice({ kind: 'error', text: err?.message || 'Could not update online lookup setting' });
                  }
                }}
              />
              Enable Google Vision + Wikidata lookup
            </label>
            {lookupStatus?.enabled && (
              <>
                <input
                  type="password"
                  placeholder={lookupStatus.has_api_key ? 'API key saved (update…)' : 'Google Vision API key'}
                  value={lookupKeyInput}
                  onChange={(e) => setLookupKeyInput(e.target.value)}
                  aria-label="Google Vision API key"
                  style={{ width: 200, padding: '4px 8px' }}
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
                    setNotice({ kind: 'success', text: 'Google Cloud Vision API key stored securely in this profile.' });
                  } catch (err: any) {
                    setNotice({ kind: 'error', text: err?.message || 'Could not save API key' });
                  }
                }}>Save key</button>
              </>
            )}
          </div>
        )}
      </div>

      {/* Gallery Grid / List */}
      <CatalogueStatus state={searchPending ? 'loading' : galleryState} list="actresses" onRetry={refreshGallery} />
      {!showGallery ? null : items.length === 0 ? (
        <div className="panel" style={{ textAlign: 'center', padding: 40 }}>
          <Users size={28} style={{ color: 'var(--text-muted)', marginBottom: 8 }} />
          <h2 style={{ marginBottom: 6 }}>No actresses match right now</h2>
          <p style={{ color: 'var(--text-secondary)', marginTop: 0 }}>
            First ingest videos under Folders, then run <strong>Scan new videos for faces</strong>. Face Scan saves faces and Auto Grouping builds these cards.
          </p>
          {(searchQuery || favoritesOnly || namedFilter !== 'all') && (
            <button onClick={() => {
              onSearchQueryChange('');
              onFavoritesOnlyChange(false);
              setNamedFilter('all');
              onPageChange(1);
            }}>
              Clear filters
            </button>
          )}
        </div>
      ) : (
        <div
          className={actressViewMode === 'list' ? 'actress-list-view' : `actress-grid grid-${actressViewMode}`}
          data-testid="actresses-collection-container"
        >
          {items.map((act) => {
            const selIdx = mergeSelected.indexOf(act.id);
            const isSel = selIdx !== -1;
            const isList = actressViewMode === 'list';
            return (
              <div key={act.id} className={`${isList ? 'actress-list-row' : 'actress-card'} ${isSel ? 'selected-merge' : ''}`}>
                <div className="actress-portrait" onClick={() => onSelectActress(act.id)}>
                  {act.cover_asset_rel ? (
                    <img
                      src={assetUrl(profile, act.cover_asset_rel, act.cover_asset_rel)}
                      alt={act.display_name}
                      loading="lazy"
                      decoding="async"
                      style={{ objectPosition: 'center 18%' }}
                    />
                  ) : (
                    <div className="media-placeholder"><Users size={24} /></div>
                  )}
                  {!isList && (
                    <span className="media-chip">{act.video_count} {act.video_count === 1 ? 'video' : 'videos'}</span>
                  )}
                </div>
                <div className="actress-card-body">
                  <div className="actress-name-row">
                    {renamingId === act.id ? (
                      <div style={{ display: 'flex', gap: 4, width: '100%' }}>
                        <input
                          type="text"
                          value={renameDraft}
                          onChange={(e) => setRenameDraft(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') { e.preventDefault(); void handleRenameSubmit(act.id); }
                            if (e.key === 'Escape') { e.preventDefault(); setRenamingId(null); }
                          }}
                          aria-label="Rename actress"
                          style={{ flex: 1, minWidth: 0, padding: '3px 6px' }}
                          autoFocus
                        />
                        <button style={{ padding: '3px 6px' }} aria-label="Save name" onClick={() => void handleRenameSubmit(act.id)}><Check size={12} /></button>
                        <button style={{ padding: '3px 6px' }} aria-label="Cancel rename" onClick={() => setRenamingId(null)}><X size={12} /></button>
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
                          title="Rename actress"
                        >
                          <Pencil size={12} />{actressViewMode !== 'small' && ' Rename'}
                        </button>
                      </>
                    )}
                  </div>
                  {isList && (
                    <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                      {act.video_count} {act.video_count === 1 ? 'video' : 'videos'}
                      {!act.is_named ? ' · Unnamed' : ''}
                    </div>
                  )}
                  {act.aliases.length > 0 && (
                    <div style={{ fontSize: 11.5, color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                      aka {act.aliases.join(', ')}
                    </div>
                  )}
                  {isSel && (
                    <div style={{ marginTop: 2 }}>
                      <span className={`badge ${selIdx === 0 ? 'badge-keep' : 'badge-absorb'}`}>
                        {selIdx === 0 ? 'Keep (1st)' : 'Merge into #1 (2nd)'}
                      </span>
                    </div>
                  )}
                  <div className="actress-card-footer">
                    <button
                      className="btn-quiet"
                      style={{ padding: '4px 6px' }}
                      aria-label={act.is_favorite ? `Unfavorite ${act.display_name}` : `Favorite ${act.display_name}`}
                      onClick={() => void handleToggleFav(act)}
                    >
                      <Heart size={14} fill={act.is_favorite ? 'var(--accent-rose)' : 'none'} color={act.is_favorite ? 'var(--accent-rose)' : undefined} />
                    </button>
                    <button
                      className={isSel ? 'btn-primary' : ''}
                      style={{ padding: '4px 8px', fontSize: 11.5 }}
                      onClick={() => handleToggleMergeSelect(act.id)}
                    >
                      {isSel ? (selIdx === 0 ? 'Keep #1' : 'Merge #2') : (actressViewMode === 'small' ? 'Merge' : 'Select to merge')}
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Merge Confirmation Modal */}
      <AnimatePresence>
      {mergeConfirmOpen && mergeSelected.length === 2 && (
        <ModalFrame key="merge-confirm" onBackdropClick={() => !mergeBusy && setMergeConfirmOpen(false)}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <h2 style={{ margin: 0 }}>Confirm actress merge</h2>
              <button className="btn-quiet" disabled={mergeBusy} onClick={() => setMergeConfirmOpen(false)} aria-label="Close">
                <X size={15} />
              </button>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginTop: 0 }}>
              This combines both groups under the first selected actress. Videos, aliases, and face observations move to the kept group.
            </p>
            <div className="panel" style={{ fontSize: 13 }}>
              <div style={{ marginBottom: 6 }}>
                <span className="badge badge-keep">Keep (1st)</span>{' '}
                <strong>{keepItem?.display_name ?? `#${mergeSelected[0]}`}</strong>
                {keepItem && ` · ${keepItem.video_count} ${keepItem.video_count === 1 ? 'video' : 'videos'}`}
              </div>
              <div>
                <span className="badge badge-absorb">Merge into #1 (2nd)</span>{' '}
                <strong>{absorbItem?.display_name ?? `#${mergeSelected[1]}`}</strong>
                {absorbItem && ` · ${absorbItem.video_count} ${absorbItem.video_count === 1 ? 'video' : 'videos'}`}
              </div>
            </div>
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
              <button disabled={mergeBusy} onClick={() => setMergeConfirmOpen(false)}>Cancel</button>
              <button className="btn-primary" disabled={mergeBusy} onClick={() => void handleMergeSelected()}>
                {mergeBusy ? 'Merging…' : 'Confirm merge'}
              </button>
            </div>
        </ModalFrame>
      )}
      </AnimatePresence>

      {/* Pagination Bar */}
      {showGallery && (
        <div className="pagination-bar" data-testid="actress-pagination">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <span>Per page:</span>
            <select
              value={pageSize}
              onChange={(e) => { onPageSizeChange(Number(e.target.value) as PageSize); onPageChange(1); }}
              aria-label="Actresses per page"
            >
              {PAGE_SIZE_OPTIONS.map((ps) => <option key={ps} value={ps}>{ps}</option>)}
            </select>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <button disabled={page <= 1} onClick={() => onPageChange(page - 1)}>Previous</button>
            <span data-testid="actress-page-indicator">Page <AnimatedNumber value={page} /> of <AnimatedNumber value={totalPages} /></span>
            <button disabled={page >= totalPages} onClick={() => onPageChange(page + 1)}>Next</button>
          </div>
        </div>
      )}

      {lookupModals}
    </div>
  );
};
