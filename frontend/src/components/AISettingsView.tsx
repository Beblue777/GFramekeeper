import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle, CheckCircle2, ChevronDown, ChevronRight, Cpu, Download, Folder, FolderOpen,
  HardDrive, Info, Pause, Play, RefreshCw, RotateCcw, Sparkles, Square, Trash2, X,
} from 'lucide-react';
import { apiRequest, assetUrl, formatBytes, pickFolderNative } from '../api/client';
import { invalidateProfileCache } from '../api/cache';
import type { DownloadStatus, FaceEnsembleStack, ModelPack, ProfileId, SourceFolder } from '../types';
import { AnimatedNumber } from './AnimatedNumber';
import { ProgressFill } from './ProgressFill';
import { SegmentedGlass } from './SegmentedGlass';

interface AISettingsViewProps {
  profile: ProfileId;
  epoch: number;
  sources: SourceFolder[];
  downloadUpdates: Record<string, DownloadStatus>;
}

type PackFilter = 'all' | 'tagging' | 'face' | 'installed';
type SettingsTab = 'tagging' | 'faces' | 'models';
type ReviewMode = 'selective' | 'qwen_only' | 'full_review';

const REVIEW_PRESETS: Array<{
  id: ReviewMode;
  title: string;
  badge?: string;
  speed: string;
  size: string;
  accuracy: string;
}> = [
  {
    id: 'selective',
    title: 'Selective',
    badge: 'Default',
    speed: 'Fastest of the three',
    size: 'Full pack · ~10.5 GB VRAM peak',
    accuracy: 'Escalates only when a face pair is uncertain',
  },
  {
    id: 'qwen_only',
    title: 'Qwen-only',
    speed: 'Faster single-model pass',
    size: '~6 GB download · lower VRAM',
    accuracy: 'Uses Qwen2.5-VL 7B only',
  },
  {
    id: 'full_review',
    title: 'Full review',
    speed: 'Slowest',
    size: 'Full pack · ~10.5 GB VRAM peak',
    accuracy: 'Runs all 3 models on every pair',
  },
];

function formatEta(bytesRemaining: number, speedBps: number): string {
  if (!speedBps || speedBps <= 1024 || bytesRemaining <= 0) return '';
  const sec = Math.max(1, Math.round(bytesRemaining / speedBps));
  if (sec < 60) return `~${sec}s left`;
  if (sec < 3600) return `~${Math.floor(sec / 60)}m ${sec % 60}s left`;
  return `~${Math.floor(sec / 3600)}h ${Math.floor((sec % 3600) / 60)}m left`;
}

function resolvePackState(pack: ModelPack, dl?: DownloadStatus) {
  const dlIsActive = Boolean(
    dl && (dl.state === 'Connecting' || dl.state === 'Downloading' || dl.state === 'Verifying' || dl.state === 'Paused' || dl.state === 'Failed'),
  );
  const state = dlIsActive
    ? dl!.state
    : (dl?.state === 'Ready' && !pack.ready ? pack.state : (dl?.state && dl.state !== 'Not Installed' ? dl.state : pack.state));
  const activeDl = state === 'Connecting' || state === 'Downloading' || state === 'Verifying';
  return { state, activeDl, dlIsActive };
}

function ToggleRow({
  checked,
  onChange,
  title,
  subtitle,
  testId,
  extra,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  title: string;
  subtitle: string;
  testId?: string;
  extra?: React.ReactNode;
}) {
  return (
    <label className="ai-toggle-row">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        data-testid={testId}
      />
      <span className="ai-toggle-copy">
        <span className="ai-toggle-title">{title}</span>
        <span className="ai-toggle-subtitle">{subtitle}</span>
      </span>
      {extra}
    </label>
  );
}

export const AISettingsView: React.FC<AISettingsViewProps> = ({
  profile, epoch, sources, downloadUpdates,
}) => {
  // Keep initialized=false until saved backend settings hydrate so defaults are never written back prematurely.
  const [initialized, setInitialized] = useState(false);
  const [modelFolder, setModelFolder] = useState('');
  const [defaultModelFolder, setDefaultModelFolder] = useState('');
  const [installedModelsBytes, setInstalledModelsBytes] = useState<number>(0);
  const [visionRuntimeAvailable, setVisionRuntimeAvailable] = useState<boolean>(true);
  const [selectedTagger, setSelectedTagger] = useState('');
  const [combineAdultWithClip, setCombineAdultWithClip] = useState(true);
  const [reviewMode, setReviewMode] = useState<ReviewMode>('selective');
  const [useVisionForFaces, setUseVisionForFaces] = useState(true);
  const [preferGpu, setPreferGpu] = useState(true);
  const [faceEnsembleEnabled, setFaceEnsembleEnabled] = useState(true);
  const [filterMaleCostars, setFilterMaleCostars] = useState(true);
  const [hideMaleCostarGroups, setHideMaleCostarGroups] = useState(false);
  const [enableRotatedDetection, setEnableRotatedDetection] = useState(true);
  const [enableTemporalTracklets, setEnableTemporalTracklets] = useState(true);
  const [enableAsnormGraph, setEnableAsnormGraph] = useState(true);
  const [enableFolderAssisted, setEnableFolderAssisted] = useState(true);
  const [clusteringMode, setClusteringMode] = useState<'legacy_pairwise' | 'global_graph'>('legacy_pairwise');
  const [prefer512d, setPrefer512d] = useState(true);
  const [calPairs, setCalPairs] = useState<any[]>([]);
  const [calIndex, setCalIndex] = useState(0);
  const [calSweep, setCalSweep] = useState<any>(null);
  const [calBusy, setCalBusy] = useState(false);
  const [calNotice, setCalNotice] = useState('');
  const [enableBodyCues, setEnableBodyCues] = useState(true);
  const [enableAdapter, setEnableAdapter] = useState(true);
  const [enablePrototypes, setEnablePrototypes] = useState(true);
  const [enableIncremental, setEnableIncremental] = useState(true);
  const [enableScanQueue, setEnableScanQueue] = useState(true);
  const [enableHwaccel, setEnableHwaccel] = useState(true);
  const [enableGpuBatch, setEnableGpuBatch] = useState(true);
  const [adapterStatus, setAdapterStatus] = useState<any>(null);
  const [adapterBusy, setAdapterBusy] = useState(false);
  const [faceStack, setFaceStack] = useState<FaceEnsembleStack | null>(null);
  const [packs, setPacks] = useState<ModelPack[]>([]);
  const [downloads, setDownloads] = useState<Record<string, DownloadStatus>>({});
  const [hardware, setHardware] = useState<any>(null);
  const [secondaryFace, setSecondaryFace] = useState<{ id: string; name: string; ready: boolean; is_upgraded: boolean } | null>(null);
  const [readiness, setReadiness] = useState<any>(null);
  const [autoCheckUpdates, setAutoCheckUpdates] = useState(true);
  const [lastUpdateCheckAt, setLastUpdateCheckAt] = useState<number | null>(null);
  const [updatesAvailableCount, setUpdatesAvailableCount] = useState(0);
  const [checkingUpdates, setCheckingUpdates] = useState(false);
  const [applyingUpdates, setApplyingUpdates] = useState(false);
  const [showAdvancedPipeline, setShowAdvancedPipeline] = useState(false);
  const [showHowItWorks, setShowHowItWorks] = useState(false);
  const [settingsTab, setSettingsTab] = useState<SettingsTab>('tagging');
  const [packFilter, setPackFilter] = useState<PackFilter>('all');
  const [confirmRemovePackId, setConfirmRemovePackId] = useState<string | null>(null);

  const autoCheckedRef = useRef<string>('');
  const sessionRef = useRef<string>(`${profile}:${epoch}`);
  const modelFolderDirtyRef = useRef<boolean>(false);
  const hydratedCompletionRef = useRef<Record<string, string>>({});
  const lastServerSnapshotRef = useRef<any | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const settingsSeqRef = useRef<number>(0);
  const saveSeqRef = useRef<number>(0);
  const saveInFlightRef = useRef<number>(0);
  const saveChainRef = useRef<Promise<void>>(Promise.resolve());

  // Analysis preview & scope controls
  const [scope, setScope] = useState<'all' | 'source'>('all');
  const [scopeSourceId, setScopeSourceId] = useState<string>('');
  const [includePrev, setIncludePrev] = useState(false);
  const [preview, setPreview] = useState<any | null>(null);
  const analysisRequest = useRef(0);
  const [analysisBusy, setAnalysisBusy] = useState(false);
  useEffect(() => {
    setPreview(null);
    setAnalysisBusy(false);
    return () => { analysisRequest.current++; };
  }, [profile, epoch, scope, scopeSourceId, includePrev, selectedTagger, reviewMode]);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');

  // Reset scroll offset whenever switching AI Settings sub-tabs.
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    if (typeof el.scrollTo === 'function') {
      el.scrollTo({ top: 0 });
    } else {
      el.scrollTop = 0;
    }
  }, [settingsTab]);

  // Auto-dismiss transient success/info notices without hiding errors.
  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(''), 4500);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const applyServerSnapshot = (res: any, preserveFolderDraft: boolean) => {
    lastServerSnapshotRef.current = res;
    if (!preserveFolderDraft || !modelFolderDirtyRef.current) {
      setModelFolder(res.settings.model_folder || '');
      modelFolderDirtyRef.current = false;
    }
    setDefaultModelFolder(res.default_model_folder || res.settings.default_model_folder || '');
    setInstalledModelsBytes(typeof res.installed_models_bytes === 'number' ? res.installed_models_bytes : 0);
    if (typeof res.vision_runtime_available === 'boolean') {
      setVisionRuntimeAvailable(res.vision_runtime_available);
    }
    setSelectedTagger(res.settings.selected_tagger || 'clip-vit-b32');
    setCombineAdultWithClip(res.settings.combine_adult_with_clip !== false);
    setReviewMode(res.settings.review_mode || 'selective');
    setUseVisionForFaces(Boolean(res.settings.use_vision_for_faces));
    setPreferGpu(res.settings.prefer_gpu !== false);
    setFaceEnsembleEnabled(res.settings.face_ensemble_enabled !== false);
    setFilterMaleCostars(res.settings.filter_male_costars !== false);
    setHideMaleCostarGroups(Boolean(res.settings.hide_male_costar_groups));
    setEnableRotatedDetection(res.settings.enable_rotated_face_detection !== false);
    setEnableTemporalTracklets(res.settings.enable_temporal_tracklets !== false);
    setEnableAsnormGraph(res.settings.enable_asnorm_graph_clustering !== false);
    setEnableFolderAssisted(res.settings.enable_folder_assisted_grouping !== false);
    setClusteringMode(res.settings.clustering_mode === 'global_graph' ? 'global_graph' : 'legacy_pairwise');
    setPrefer512d(res.settings.prefer_512d_backbone !== false);
    setEnableBodyCues(res.settings.enable_body_cues !== false);
    setEnableAdapter(res.settings.enable_grouping_adapter !== false);
    setEnablePrototypes(res.settings.enable_multi_prototypes !== false);
    setEnableIncremental(res.settings.enable_incremental_grouping === true);
    setEnableScanQueue(res.settings.enable_face_scan_queue !== false);
    setEnableHwaccel(res.settings.enable_hwaccel_frames !== false);
    setEnableGpuBatch(res.settings.enable_gpu_batching !== false);
    setFaceStack(res.face_ensemble_stack || null);
    setAutoCheckUpdates(res.settings.auto_check_model_updates !== false);
    setLastUpdateCheckAt(res.settings.last_model_update_check_at ?? null);
    setPacks(res.packs || []);
    setDownloads(res.downloads || {});
    setHardware(res.hardware || null);
    setSecondaryFace(res.secondary_face_model || null);
    setReadiness(res.active_readiness || null);
    setUpdatesAvailableCount(res.updates_available_count ?? 0);
  };

  const hydrate = async (preserveFolderDraft = false, signal?: AbortSignal) => {
    const seq = ++settingsSeqRef.current;
    const saveSeqAtStart = saveSeqRef.current;
    const res = await apiRequest<any>('/api/ai/settings', signal ? { signal } : undefined);
    if (signal?.aborted || seq !== settingsSeqRef.current) return;
    if (saveInFlightRef.current > 0 || saveSeqRef.current !== saveSeqAtStart) return;
    applyServerSnapshot(res, preserveFolderDraft);
    setInitialized(true);

    apiRequest<any>('/api/grouping/adapter', signal ? { signal } : undefined)
      .then((adRes) => {
        if (!signal?.aborted && adRes?.adapter) setAdapterStatus(adRes.adapter);
      })
      .catch(() => {});

    const sessionKey = `${profile}:${epoch}`;
    if (res.auto_check_due && autoCheckedRef.current !== sessionKey) {
      autoCheckedRef.current = sessionKey;
      handleCheckUpdates(true).catch(() => {});
    }
  };

  useEffect(() => {
    const ac = new AbortController();
    sessionRef.current = `${profile}:${epoch}`;
    setInitialized(false);
    // Clear profile-scoped state immediately so Super User data never leaks into Default.
    setCalPairs([]);
    setCalIndex(0);
    setCalSweep(null);
    setCalNotice('');
    setCalBusy(false);
    setAdapterStatus(null);
    setScope('all');
    setScopeSourceId('');
    setIncludePrev(false);
    setPreview(null);
    setNotice('');
    setError('');
    modelFolderDirtyRef.current = false;
    hydrate(false, ac.signal).catch((err) => {
      if (err?.name === 'AbortError') return;
      setError(err?.message || 'Could not load AI settings');
    });
    return () => ac.abort();
  }, [profile, epoch]);

  // Merge live SSE download updates without triggering hydrate() on every chunk.
  useEffect(() => {
    const entries = Object.entries(downloadUpdates);
    if (entries.length === 0) return;
    setDownloads((prev) => ({ ...prev, ...downloadUpdates }));

    if (!initialized) return;
    let shouldHydrate = false;
    for (const [pid, dl] of entries) {
      if (dl.state === 'Ready' || dl.state === 'Failed' || dl.state === 'Not Installed') {
        const marker = `${dl.state}:${dl.updated_at ?? dl.bytes_received}`;
        if (hydratedCompletionRef.current[pid] !== marker) {
          hydratedCompletionRef.current[pid] = marker;
          shouldHydrate = true;
        }
      }
    }
    if (shouldHydrate) {
      hydrate(true).catch(() => {});
    }
  }, [downloadUpdates, initialized]);

  const saveSettings = async (patch: Record<string, any>, successMsg = 'AI settings saved.') => {
    if (!initialized) return;
    const seq = ++saveSeqRef.current;
    const reqSession = sessionRef.current;
    saveInFlightRef.current += 1;
    setError('');
    setNotice('');
    const run = async () => {
      try {
        // A save still waiting when the profile changes must not land in the other profile.
        if (sessionRef.current !== reqSession) return;
        const res = await apiRequest<any>('/api/ai/settings', {
          method: 'PUT',
          body: JSON.stringify(patch),
        });
        if (sessionRef.current !== reqSession) return;
        // Keep this even when a newer save is waiting: if that one fails, this is what was stored.
        lastServerSnapshotRef.current = res;
        if (seq !== saveSeqRef.current) return;
        if ('model_folder' in patch || 'reset_model_folder' in patch) {
          modelFolderDirtyRef.current = false;
        }
        applyServerSnapshot(res, true);
        setPreview(null);
        if ('hide_male_costar_groups' in patch || 'filter_male_costars' in patch) {
          invalidateProfileCache(profile, true);
        }
        setNotice(successMsg);
      } catch (err: any) {
        if (sessionRef.current !== reqSession || seq !== saveSeqRef.current) return;
        if (lastServerSnapshotRef.current) {
          applyServerSnapshot(lastServerSnapshotRef.current, true);
        }
        setError(err?.message || 'Failed to save AI settings');
      } finally {
        saveInFlightRef.current = Math.max(0, saveInFlightRef.current - 1);
      }
    };
    const next = saveChainRef.current.then(run, run);
    saveChainRef.current = next.then(() => undefined, () => undefined);
    await next;
  };

  const handleBrowseFolder = async () => {
    setError('');
    try {
      const picked = await pickFolderNative();
      if (picked) {
        modelFolderDirtyRef.current = false;
        setModelFolder(picked);
        await saveSettings({ model_folder: picked }, 'Model folder updated.');
      }
    } catch (err: any) {
      setError(err?.message || 'Could not open folder picker');
    }
  };

  const handleOpenModelFolder = async () => {
    setError('');
    try {
      await apiRequest('/api/ai/model-folder/open', { method: 'POST' });
    } catch (err: any) {
      setError(err?.message || 'Could not open model folder in Explorer');
    }
  };

  const handleRefresh = async () => {
    setError('');
    setNotice('');
    try {
      await hydrate(true);
      setNotice('Refreshed AI settings and model status.');
    } catch (err: any) {
      setError(err?.message || 'Could not refresh AI settings');
    }
  };

  const handleAnalysis = async (action: 'preview' | 'run') => {
    if (!initialized || analysisBusy || (scope === 'source' && !scopeSourceId)) return;
    const request = ++analysisRequest.current;
    setAnalysisBusy(true);
    setError('');
    setNotice('');
    setPreview(null);
    try {
      const res = await apiRequest<any>(`/api/ai/analysis/${action}`, {
        method: 'POST',
        body: JSON.stringify({
          scope,
          source_id: scope === 'source' ? Number(scopeSourceId) : null,
          include_previously_analyzed: includePrev,
        }),
      });
      if (request !== analysisRequest.current) return;
      if (action === 'preview') setPreview(res);
      else setNotice('Video tagging started. Follow its progress in Job Status.');
    } catch (err: any) {
      if (request === analysisRequest.current) setError(err?.message || 'Could not start video tagging.');
    } finally {
      if (request === analysisRequest.current) setAnalysisBusy(false);
    }
  };

  const handleCheckUpdates = async (silent = false) => {
    setCheckingUpdates(true);
    if (!silent) {
      setError('');
      setNotice('');
    }
    try {
      const res = await apiRequest<any>('/api/ai/models/check-updates', {
        method: 'POST',
        body: JSON.stringify({ scope: 'all' }),
      });
      if (Array.isArray(res?.packs)) setPacks(res.packs);
      if (typeof res?.updates_available_count === 'number') setUpdatesAvailableCount(res.updates_available_count);
      if (typeof res?.checked_at === 'number') setLastUpdateCheckAt(res.checked_at);

      const errEntries = res?.errors ? Object.entries(res.errors as Record<string, string>) : [];
      if (!silent || (res?.updates_available_count ?? 0) > 0) {
        if ((res?.updates_available_count ?? 0) > 0) {
          setNotice(
            `Checked ${res?.checked_count ?? 0} model pack(s): found ${res.updates_available_count} update(s) ready to download & apply.`,
          );
        } else if (errEntries.length > 0) {
          const detail = errEntries.slice(0, 3).map(([k, v]) => `${k}: ${v}`).join(' · ');
          setNotice(
            `Checked ${res?.checked_count ?? 0} model pack(s) with ${errEntries.length} warning(s) (${detail}${errEntries.length > 3 ? '…' : ''}).`,
          );
        } else {
          setNotice(`Checked ${res?.checked_count ?? 0} model pack(s): all up to date.`);
        }
      }
    } catch (err: any) {
      if (!silent) {
        setError(err?.message || 'Could not check for AI model updates');
      }
    } finally {
      setCheckingUpdates(false);
    }
  };

  const handleApplyAllUpdates = async () => {
    setApplyingUpdates(true);
    setError('');
    setNotice('');
    try {
      const res = await apiRequest<any>('/api/ai/models/apply-updates', {
        method: 'POST',
        body: JSON.stringify({}),
      });
      setNotice(
        res?.count > 0
          ? `Downloading & applying updates for ${res.started.join(', ')}.`
          : 'No pending model updates to apply.',
      );
      await hydrate(true);
    } catch (err: any) {
      setError(err?.message || 'Failed to apply model updates');
    } finally {
      setApplyingUpdates(false);
    }
  };

  const handleDownloadAction = async (packId: string, action: 'download' | 'pause' | 'cancel', force = false) => {
    setError('');
    try {
      const qs = action === 'download' && force ? '?force=true' : '';
      const res = await apiRequest<{ download: DownloadStatus }>(`/api/ai/models/${packId}/${action}${qs}`, {
        method: 'POST',
      });
      setDownloads((prev) => ({ ...prev, [packId]: res.download }));
      if (res.download.state === 'Ready' || action === 'cancel') {
        await hydrate(true);
      }
    } catch (err: any) {
      setError(err?.message || `Download ${action} failed`);
    }
  };

  const handleUninstallPack = async (pack: ModelPack) => {
    setError('');
    setNotice('');
    setConfirmRemovePackId(null);
    try {
      const res = await apiRequest<{ action: string; freed_bytes: number }>(`/api/ai/models/${pack.id}`, {
        method: 'DELETE',
      });
      const freed = formatBytes(res.freed_bytes);
      setNotice(
        res.action === 'reverted_to_bundled'
          ? `Removed downloaded update for ${pack.name} (freed ${freed}) and reverted to bundled weights.`
          : `Removed ${pack.name} weights from disk (freed ${freed}).`,
      );
      await hydrate(true);
    } catch (err: any) {
      setError(err?.message || `Could not remove ${pack.name}`);
    }
  };

  const selectReviewMode = (mode: ReviewMode) => {
    setReviewMode(mode);
    saveSettings({ review_mode: mode });
  };

  const visiblePacks = useMemo(() => {
    return packs.filter((p) => {
      // Hide deprecated legacy packs (e.g. arcface-r100) unless already installed on disk
      if (p.deprecated && !p.ready) return false;
      if (packFilter === 'tagging') return p.family !== 'face';
      if (packFilter === 'face') return p.family === 'face';
      if (packFilter === 'installed') return p.ready;
      return true;
    });
  }, [packs, packFilter]);

  const renderInlinePackAction = (pack: ModelPack | undefined, testId: string) => {
    if (!pack) return null;
    const dl = downloads[pack.id];
    const { state, activeDl } = resolvePackState(pack, dl);
    if (pack.ready && state === 'Ready' && !pack.update_available) return null;
    if (activeDl && dl) {
      return (
        <div className="ai-inline-progress" data-testid={`${testId}-progress`}>
          <span>{state} · <AnimatedNumber value={Math.round(dl.percent)} suffix="%" /></span>
          <div className="progress-track">
            <ProgressFill value={Math.min(100, dl.percent)} />
          </div>
          <button type="button" className="btn-quiet" onClick={() => setSettingsTab('models')}>
            Open Models &amp; Storage
          </button>
        </div>
      );
    }
    return (
      <div className="ai-inline-actions">
        <button
          type="button"
          className="btn-primary"
          onClick={() => handleDownloadAction(pack.id, 'download')}
          data-testid={testId}
        >
          <Download size={13} /> {state === 'Paused' ? 'Resume pack' : state === 'Failed' ? 'Retry pack' : 'Download pack'}
        </button>
        <button type="button" className="btn-quiet" onClick={() => setSettingsTab('models')}>
          Open Models &amp; Storage
        </button>
      </div>
    );
  };

  if (!initialized) {
    return (
      <div className="content-scroll">
        <h1>AI Settings</h1>
        <p style={{ color: 'var(--text-muted)' }}>{error || 'Loading saved AI model configuration…'}</p>
      </div>
    );
  }

  const taggerPacks = packs.filter((p) => p.family !== 'face');
  const generalPacks = taggerPacks.filter((p) => p.tagger_category === 'general' || p.id === 'clip-vit-b32');
  const adultPacks = taggerPacks.filter((p) => p.tagger_category === 'adult' || p.id === 'stashtag-adult-onnx' || p.id === 'adult-content-vit');
  const reviewPacks = taggerPacks.filter((p) => p.id === 'multi-model-vision' || p.tagger_category === 'review');
  const lightweightPacks = taggerPacks.filter((p) => !generalPacks.includes(p) && !adultPacks.includes(p) && !reviewPacks.includes(p));
  const activePack = taggerPacks.find((p) => p.id === selectedTagger);
  const multiModelPack = packs.find((p) => p.id === 'multi-model-vision');
  const multiModelReady = Boolean(multiModelPack?.ready && visionRuntimeAvailable);
  const isAdultSelected = Boolean(
    activePack?.tagger_category === 'adult'
    || selectedTagger === 'stashtag-adult-onnx'
    || selectedTagger === 'adult-content-vit',
  );
  const isReviewSelected = Boolean(
    selectedTagger === 'multi-model-vision' || activePack?.tagger_category === 'review',
  );
  const isAdultOnnx = selectedTagger === 'stashtag-adult-onnx' || selectedTagger === 'adult-content-vit';
  const showReviewMode = selectedTagger === 'multi-model-vision' || useVisionForFaces;
  const activeDl = activePack ? downloads[activePack.id] : undefined;
  const activeDlRunning = activeDl && (activeDl.state === 'Connecting' || activeDl.state === 'Downloading' || activeDl.state === 'Verifying');
  const preferredAdultId = packs.some((p) => p.id === 'stashtag-adult-onnx' && p.ready)
    ? 'stashtag-adult-onnx'
    : packs.some((p) => p.id === 'adult-content-vit' && p.ready)
      ? 'adult-content-vit'
      : 'stashtag-adult-onnx';

  const isCustomFolder = Boolean(
    defaultModelFolder
    && modelFolder.trim().replace(/[\\/]+$/, '').toLowerCase() !== defaultModelFolder.trim().replace(/[\\/]+$/, '').toLowerCase(),
  );

  const readyPackCount = packs.filter((p) => p.ready).length;
  const gpu = hardware?.gpus?.[0];
  const gpuLabel = gpu
    ? `${gpu.name} · ${(gpu.vram_total_mb / 1024).toFixed(1)} GB VRAM`
    : hardware
      ? 'No NVIDIA GPU · DirectML / CPU'
      : 'Hardware not reported';

  const applyRecommended = () => {
    if (!hardware?.recommended_pack) return;
    saveSettings(
      {
        selected_tagger: hardware.recommended_pack,
        review_mode: hardware.recommended_review_mode || 'selective',
        prefer_gpu: Boolean(hardware.gpus?.length),
        use_vision_for_faces: Boolean(
          hardware.recommended_use_vision_for_faces
          ?? (multiModelReady && (hardware.max_vram_mb || 0) >= 10000),
        ),
        combine_adult_with_clip: true,
      },
      `Applied recommended setup (${hardware.recommended_pack} tagging · ${hardware.recommended_review_mode || 'selective'} grouping review).`,
    );
  };

  return (
    <div className="ai-settings-shell" data-testid="ai-settings-shell">
      <div className="content-scroll" ref={scrollContainerRef}>
        <div className="ai-settings-header">
          <div>
            <h1>AI Settings</h1>
            <div className="ai-settings-subtitle">
              Local models for face scanning, actress grouping, and video auto-tagging
            </div>
          </div>
          <button onClick={handleRefresh}><RefreshCw size={14} /> Refresh models</button>
        </div>

      <div className="ai-status-strip" data-testid="ai-status-strip">
        <div className="ai-status-metrics">
          <div className="ai-status-metric">
            <Cpu size={15} />
            <span data-testid="ai-status-gpu">{gpuLabel}</span>
          </div>
          <div className="ai-status-metric">
            <HardDrive size={15} />
            <span data-testid="ai-status-packs">
              {readyPackCount} pack{readyPackCount === 1 ? '' : 's'} ready · {formatBytes(installedModelsBytes)} installed
            </span>
          </div>
        </div>
        <div className="ai-status-actions">
          {updatesAvailableCount > 0 && (
            <button
              type="button"
              className="ai-updates-pill"
              data-testid="ai-updates-available-pill"
              onClick={() => setSettingsTab('models')}
            >
              Updates available ({updatesAvailableCount})
            </button>
          )}
          {hardware?.recommended_pack && (
            <button type="button" onClick={applyRecommended}>
              <Sparkles size={13} /> Apply recommended setup
            </button>
          )}
        </div>
      </div>
      {hardware?.recommendation_note && (
        <div className="ai-recommendation-note">{hardware.recommendation_note}</div>
      )}

      <div className="ai-how-it-works">
        <button
          type="button"
          className="btn-quiet ai-how-it-works-toggle"
          data-testid="ai-how-it-works-toggle"
          aria-expanded={showHowItWorks}
          onClick={() => setShowHowItWorks((v) => !v)}
        >
          {showHowItWorks ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
          <Info size={14} /> How it works
        </button>
        {showHowItWorks && (
          <div className="panel ai-how-it-works-body" data-testid="ai-feature-pipeline-overview">
            <h3>How each feature uses these settings</h3>
            <div className="ai-how-it-works-copy">
              <div><strong>Folder Scan and Analyze</strong> does not detect faces. Incremental scan adds new or changed videos, refreshes sidecars and filename tags, and relinks a moved or renamed file when one surviving copy uniquely matches size and quick hash. Full Scan and Analyze revisits every video, then re-analyzes tags with the active tagger. Use Tag existing videos under Auto-Tagging to refresh tags alone.</div>
              <div><strong>Face Scanning</strong> detects faces and stores embeddings with SCRFD or YuNet plus SFace and ArcFace. It does not call Vision Review. When at least one video is scanned, Face Scan finishes with Auto Grouping. If no video needed a new scan, grouping is left to Auto-Group.</div>
              <div><strong>Actress Auto Grouping</strong> clusters saved faces with AS-Norm and graph constraints. When Vision Review is on and the pack is ready, it checks at most 40 close pairs and only adds a merge on a confident match. Unclear lookalikes go to Review close matches. Re-run Auto Grouping after names, pins, reference faces, or review decisions. Use Help Auto Grouping on Actresses to label lookalike pairs.</div>
              <div><strong>Auto Tagging</strong> uses the active tagger on the Auto-Tagging tab. CLIP ViT-B/32 is the default for general scenes. Adult catalogues work best with StashTag plus CLIP, or Adult-content ViT when StashTag is not installed. The 3-step vision pack is optional review tagging, not the bulk default.</div>
            </div>
          </div>
        )}
      </div>

      <SegmentedGlass className="ai-settings-tabs" role="tablist" aria-label="AI Settings sections" data-testid="ai-settings-subtabs">
        {([
          ['tagging', 'Auto-Tagging', 'ai-settings-tab-tagging'],
          ['faces', 'Face & Grouping', 'ai-settings-tab-faces'],
          ['models', 'Models & Storage', 'ai-settings-tab-models'],
        ] as Array<[SettingsTab, string, string]>).map(([id, label, testId]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={settingsTab === id}
            className={settingsTab === id ? 'is-active' : ''}
            data-testid={testId}
            onClick={() => setSettingsTab(id)}
          >
            {label}
          </button>
        ))}
      </SegmentedGlass>

      {settingsTab === 'tagging' && (
        <div data-testid="ai-settings-panel-tagging">
          <div className="panel">
            <h3 className="ai-panel-title">Video Auto-Tagging</h3>

            <div className="ai-choice-block">
              <div className="ai-field-label">Auto-Tagging Style</div>
              <div className="ai-choice-grid">
                <button
                  type="button"
                  data-testid="tagging-mode-general-btn"
                  className={`glass-choice-card ${!isAdultSelected && !isReviewSelected ? 'is-selected' : ''}`}
                  onClick={() => {
                    setSelectedTagger('clip-vit-b32');
                    saveSettings({ selected_tagger: 'clip-vit-b32' });
                  }}
                >
                  <strong>Standard Tagging (CLIP ViT-B/32)</strong>
                  <span>Included · Fast scene, setting, attire, POV, lingerie, and production style keywords.</span>
                </button>
                <button
                  type="button"
                  data-testid="tagging-mode-adult-btn"
                  className={`glass-choice-card ${isAdultSelected ? 'is-selected' : ''}`}
                  onClick={() => {
                    if (!isAdultSelected) {
                      setSelectedTagger(preferredAdultId);
                      saveSettings({ selected_tagger: preferredAdultId });
                    }
                  }}
                >
                  <strong>Adult-Movie Auto-Tagging</strong>
                  <span>StashTag 28 acts/positions plus CLIP, or Adult-Content ViT for Explicit/Suggestive/General.</span>
                </button>
              </div>
            </div>

            <label className="ai-select-field">
              <div className="ai-field-label">Active Local Tagging Model</div>
              <select
                value={selectedTagger}
                data-testid="ai-tagger-select"
                onChange={(e) => {
                  setSelectedTagger(e.target.value);
                  saveSettings({ selected_tagger: e.target.value });
                }}
              >
                {generalPacks.length > 0 && (
                  <optgroup label="General / Standard (Included)">
                    {generalPacks.map((p) => (
                      <option key={p.id} value={p.id}>{p.name} ({p.ready ? 'Ready' : p.state})</option>
                    ))}
                  </optgroup>
                )}
                {adultPacks.length > 0 && (
                  <optgroup label="Adult Movie Auto-Tagging">
                    {adultPacks.map((p) => (
                      <option key={p.id} value={p.id}>{p.name} ({p.ready ? 'Ready' : p.state})</option>
                    ))}
                  </optgroup>
                )}
                {reviewPacks.length > 0 && (
                  <optgroup label="Optional Vision Review tagging">
                    {reviewPacks.map((p) => (
                      <option key={p.id} value={p.id}>{p.name} ({p.ready ? 'Ready' : p.state})</option>
                    ))}
                  </optgroup>
                )}
                {lightweightPacks.length > 0 && (
                  <optgroup label="Lightweight Object Taggers">
                    {lightweightPacks.map((p) => (
                      <option key={p.id} value={p.id}>{p.name} ({p.ready ? 'Ready' : p.state})</option>
                    ))}
                  </optgroup>
                )}
              </select>
              {activePack && (
                <div className="ai-field-help">{activePack.purpose}</div>
              )}
            </label>

            {isAdultOnnx && (
              <div data-testid="combine-adult-clip-row">
                <ToggleRow
                  checked={combineAdultWithClip}
                  testId="ai-combine-adult-clip-checkbox"
                  title="Pair with CLIP ViT-B/32"
                  subtitle="Adds scene, attire, and production tags alongside adult labels"
                  onChange={(next) => {
                    setCombineAdultWithClip(next);
                    saveSettings({ combine_adult_with_clip: next });
                  }}
                />
              </div>
            )}

            {activePack && !activePack.ready && (
              <div className="ai-inline-warn" data-testid="ai-tagger-missing-pack">
                <div>
                  <AlertCircle size={14} /> {activePack.name} is not installed yet. Download it to run Auto-Tagging with this model.
                </div>
                {renderInlinePackAction(activePack, 'ai-download-active-btn')}
              </div>
            )}

            {readiness?.ready && (
              <div className="ai-readiness-row" data-testid="ai-readiness-banner">
                <span className="badge badge-green"><CheckCircle2 size={13} /> Active model ready: {readiness.model_name} ({readiness.review_mode})</span>
              </div>
            )}
            {readiness && !readiness.ready && !(activePack && !activePack.ready) && (
              <div className="ai-readiness-row" data-testid="ai-readiness-banner">
                <span className="badge badge-danger"><AlertCircle size={13} /> Not ready: {readiness.reasons?.join('; ')}</span>
                {activePack && !activeDlRunning && (
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={() => handleDownloadAction(activePack.id, 'download')}
                    data-testid="ai-download-active-btn"
                  >
                    <Download size={13} /> Download {activePack.name} now
                  </button>
                )}
              </div>
            )}
          </div>

          <div className="panel">
            <h3 className="ai-panel-title">Tag existing videos</h3>
            <p className="ai-panel-lead">
              Catalogue Analysis uses the selected local model to add searchable tags to videos already in your library.
              Use it after importing files or switching taggers. It skips folder discovery, preview generation and duplicate checks.
            </p>
            <div className="glass-well ai-preview-box ai-tagging-guide" data-testid="tagging-guide">
              <div><strong>New or changed files?</strong> Run Folder Scan in Folders first. It reads filenames and metadata.</div>
              <div><strong>Already ran Full Scan and Analyze?</strong> It also runs this tagging step when the model is ready.</div>
              <div><strong>Looking for people?</strong> Use Face Scan in Actresses. Video tags are optional for grouping.</div>
            </div>
            <div className="ai-analysis-controls">
              <select aria-label="Videos to tag" value={scope} onChange={(e) => { setScope(e.target.value as 'all' | 'source'); setPreview(null); }}>
                <option value="all">Entire active profile catalogue</option>
                <option value="source">Specific source folder</option>
              </select>
              {scope === 'source' && (
                <select aria-label="Folder to tag" value={scopeSourceId} onChange={(e) => { setScopeSourceId(e.target.value); setPreview(null); }}>
                  <option value="">Choose folder…</option>
                  {sources.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
                </select>
              )}
              <button
                onClick={() => void handleAnalysis('preview')}
                disabled={!initialized || analysisBusy || (scope === 'source' && !scopeSourceId)}
                data-testid="preview-analysis-btn"
              >
                Preview video count
              </button>
              <button
                className="btn-primary"
                onClick={() => void handleAnalysis('run')}
                disabled={!initialized || analysisBusy || !readiness?.ready || preview?.video_count === 0 || (scope === 'source' && !scopeSourceId)}
                data-testid="run-analysis-btn"
              >
                <Sparkles size={14} /> Tag videos
              </button>
            </div>
            <ToggleRow
              checked={includePrev}
              title="Retag videos already processed by this model"
              subtitle="By default, videos last tagged by this model are skipped. Retagging or switching models replaces old visual tags and keeps rejected tags excluded."
              onChange={(next) => { setIncludePrev(next); setPreview(null); }}
            />
            {scope === 'source' && !scopeSourceId && (
              <div className="ai-warn-text">
                Select a folder above to preview or analyze just that source.
              </div>
            )}

            {preview && (
              <div className="glass-well ai-preview-box" data-testid="analysis-preview-box">
                {preview.video_count === 0 && <div role="status">No videos to tag in this scope. Choose another folder, enable retagging, or preview again after a scan.</div>}
                <div><strong>{preview.video_count} videos to tag</strong> · {scope === 'source'
                  ? sources.find((s) => String(s.id) === scopeSourceId)?.name : 'Entire profile'}</div>
                <div>{preview.previously_analyzed_count} last tagged by this model · {preview.include_previously_analyzed ? 'Included' : 'Skipped'}</div>
                <div>
                  <strong>{preview.model_name}</strong>{' '}
                  {preview.ready ? (
                    <span className="badge badge-green">Ready</span>
                  ) : (
                    <span className="badge badge-danger">Blocked — {preview.reasons?.join(' · ')}</span>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {settingsTab === 'faces' && (
        <div data-testid="ai-settings-panel-faces">
          <div className="panel">
            <div className="ai-panel-head">
              <h3 className="ai-panel-title">Face &amp; Grouping</h3>
              {faceStack ? (
                <div className="ai-badge-row">
                  <span className="badge badge-green" data-testid="ai-face-stack-badge">Detector: {faceStack.detector}</span>
                  <span className={`badge ${faceStack.adaface_ready || faceStack.w600k_ready ? 'badge-green' : ''}`}>
                    Backbones: {faceStack.backbones.join(' + ')}
                  </span>
                  <span className="badge">ONNX EP: {faceStack.active_provider}</span>
                </div>
              ) : secondaryFace ? (
                <span className={`badge ${secondaryFace.is_upgraded ? 'badge-green' : ''}`} data-testid="ai-secondary-face-badge">
                  Dual-Model Face AI: SFace + {secondaryFace.name}
                </span>
              ) : null}
            </div>

            <div className="glass-well ai-grouping-note">
              <strong>How grouping works:</strong> Detect faces, keep the female lead, extract embeddings
              ({faceStack ? faceStack.backbones.join(' + ') : 'ArcFace W600K + SFace'}), then cluster with the selected grouping mode
              {useVisionForFaces ? ' and optional Multi-model Vision Review on borderline pairs.' : '.'}
            </div>

            <div className="ai-toggle-stack">
              <ToggleRow
                checked={filterMaleCostars}
                title="Prioritize female leads"
                subtitle="Keeps unnamed male co-stars from becoming the primary actress"
                onChange={(next) => {
                  setFilterMaleCostars(next);
                  saveSettings({ filter_male_costars: next });
                }}
              />
              <ToggleRow
                checked={hideMaleCostarGroups}
                title="Hide empty male co-star cards"
                subtitle="Removes unnamed 0-video male groups from Actresses"
                onChange={(next) => {
                  setHideMaleCostarGroups(next);
                  saveSettings({ hide_male_costar_groups: next });
                }}
              />
              <ToggleRow
                checked={enableFolderAssisted}
                testId="ai-folder-assisted-toggle"
                title="Folder-assisted grouping"
                subtitle="Uses performer folders and filename patterns. Turn off for studio or series folders that mix actresses."
                onChange={(next) => {
                  setEnableFolderAssisted(next);
                  saveSettings({ enable_folder_assisted_grouping: next });
                }}
              />
              <ToggleRow
                checked={prefer512d}
                testId="ai-prefer-512d-toggle"
                title="512-D primary backbone"
                subtitle="Uses ArcFace W600K, and AdaFace IR-101 when Ready, for merge scoring. SFace stays the fallback."
                onChange={(next) => {
                  setPrefer512d(next);
                  saveSettings({ prefer_512d_backbone: next });
                }}
              />
              <ToggleRow
                checked={enableBodyCues}
                testId="ai-body-cues-toggle"
                title="Body, outfit and hair cues"
                subtitle="Uses same-scene appearance to keep weak faces on the right within-video track. Never merges across videos."
                onChange={(next) => {
                  setEnableBodyCues(next);
                  saveSettings({ enable_body_cues: next });
                }}
              />
              <ToggleRow
                checked={enableAdapter}
                testId="ai-adapter-toggle"
                title="Learn from corrections"
                subtitle="Auto Grouping learns locally from review decisions, separations and pinned faces. Skips do not train it. Each model needs at least six usable Same and six Different pairs, including independent validation examples."
                onChange={(next) => {
                  setEnableAdapter(next);
                  saveSettings({ enable_grouping_adapter: next });
                }}
              />
              <div data-testid="ai-adapter-status" className="ai-muted">
                <strong>{!enableAdapter ? 'Learning disabled' : adapterStatus?.active ? 'Validated adapter active' : 'Using baseline matching'}</strong>
                {adapterStatus?.spaces && Object.keys(adapterStatus.spaces).length > 0
                  ? Object.keys(adapterStatus.spaces).map((key) => {
                    const model = adapterStatus.spaces[key];
                    const name = ({ w600k: 'ArcFace', adaface: 'AdaFace', sface: 'SFace' } as Record<string, string>)[key] ?? key;
                    return (
                      <div key={key} style={{ marginTop: 6 }}>
                        <strong>{name}</strong> · {model.same_labels} Same · {model.diff_labels} Different
                        <div>{model.active ? 'Passed validation' : model.reason}</div>
                        {model.validation_pairs != null && (
                          <div>
                            {model.training_pairs} training pairs · {model.validation_pairs} validation pairs
                            {model.overlapping_pairs_excluded > 0 && ` · ${model.overlapping_pairs_excluded} excluded for overlap`}
                            {model.held_out_false_merges_baseline != null && model.validation_diff != null && (
                              <div>
                                Baseline → learned on validation pairs · False matches {model.held_out_false_merges_baseline} → {model.held_out_false_merges_adapter} of {model.validation_diff}
                                {' · '}Correct matches {model.held_out_true_pairs_baseline} → {model.held_out_true_pairs_adapter} of {model.validation_same}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })
                  : <div>{adapterStatus?.reason || 'No training results yet'}</div>}
              </div>
              <div style={{ display: 'flex', gap: 8, marginBottom: 8 }}>
                <button type="button" className="btn" data-testid="ai-adapter-retrain" disabled={!initialized || adapterBusy} onClick={async () => {
                  if (!initialized || adapterBusy) return;
                  setAdapterBusy(true);
                  try {
                    const res = await apiRequest<any>('/api/grouping/adapter/retrain', { method: 'POST' });
                    setAdapterStatus(res.adapter);
                    setError('');
                  } catch (err: any) {
                    setError(err?.message || 'Could not retrain grouping adapter');
                  } finally {
                    setAdapterBusy(false);
                  }
                }}>Retrain</button>
                <button type="button" className="btn" data-testid="ai-adapter-reset" disabled={!initialized || adapterBusy} onClick={async () => {
                  if (!initialized || adapterBusy) return;
                  setAdapterBusy(true);
                  try {
                    const res = await apiRequest<any>('/api/grouping/adapter/reset', { method: 'POST' });
                    setAdapterStatus(res.adapter);
                    setError('');
                  } catch (err: any) {
                    setError(err?.message || 'Could not reset grouping adapter');
                  } finally {
                    setAdapterBusy(false);
                  }
                }}>Reset</button>
              </div>
              <ToggleRow
                checked={enablePrototypes}
                testId="ai-prototypes-toggle"
                title="Several face profiles per actress"
                subtitle="Keeps a few prototypes for makeup, era, lighting, and pose instead of one centroid."
                onChange={(next) => {
                  setEnablePrototypes(next);
                  saveSettings({ enable_multi_prototypes: next });
                }}
              />
              <ToggleRow
                checked={enableIncremental}
                testId="ai-incremental-toggle"
                title="Incremental Auto-group"
                subtitle="Speeds up manual matching of new faces. Face Scan and regrouping after corrections always use full grouping."
                onChange={(next) => {
                  setEnableIncremental(next);
                  saveSettings({ enable_incremental_grouping: next });
                }}
              />
              <ToggleRow
                checked={enableScanQueue}
                testId="ai-scan-queue-toggle"
                title="Background Face Scan queue"
                subtitle="Keeps Face Scan jobs across worker restarts, with pause and resume."
                onChange={(next) => {
                  setEnableScanQueue(next);
                  saveSettings({ enable_face_scan_queue: next });
                }}
              />
              <ToggleRow
                checked={enableHwaccel}
                testId="ai-hwaccel-toggle"
                title="Hardware frame decode"
                subtitle="Tries CUDA, D3D11VA, or DXVA2 for Face Scan frames, then falls back to software."
                onChange={(next) => {
                  setEnableHwaccel(next);
                  saveSettings({ enable_hwaccel_frames: next });
                }}
              />
              <ToggleRow
                checked={enableGpuBatch}
                testId="ai-gpu-batch-toggle"
                title="GPU batching"
                subtitle="Batches face crops through the recognizers when a GPU provider is available."
                onChange={(next) => {
                  setEnableGpuBatch(next);
                  saveSettings({ enable_gpu_batching: next });
                }}
              />
              <div className="ai-field-label">Clustering mode</div>
              <div
                className="ai-review-presets"
                role="radiogroup"
                aria-label="Clustering mode"
                data-testid="ai-clustering-mode"
              >
                {([
                  ['legacy_pairwise', 'Legacy pairwise', 'Current multi-pass grouping with folder and filename corroboration'],
                  ['global_graph', 'Global graph', 'Mutual-kNN communities with must-link and cannot-link constraints'],
                ] as const).map(([id, title, subtitle]) => (
                  <button
                    key={id}
                    type="button"
                    role="radio"
                    aria-checked={clusteringMode === id}
                    data-testid={`ai-clustering-${id}`}
                    className={`glass-choice-card ai-review-preset ${clusteringMode === id ? 'is-selected' : ''}`}
                    onClick={() => {
                      setClusteringMode(id);
                      saveSettings({ clustering_mode: id });
                    }}
                  >
                    <strong>{title}</strong>
                    <span>{subtitle}</span>
                  </button>
                ))}
              </div>
              <div className="ai-review-block" data-testid="ai-calibration-panel">
                <div className="ai-field-label">Threshold calibration</div>
                <p className="ai-muted">Label face pairs as Same, Different, or Skip without changing actress cards. vHotpot then sweeps thresholds on a copy of the catalogue and prefers zero false merges. The same teaching controls also live under Actresses → Help Auto Grouping.</p>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn"
                    data-testid="ai-calibration-load"
                    disabled={!initialized || calBusy}
                    onClick={async () => {
                      if (!initialized) return;
                      const reqSession = sessionRef.current;
                      setCalBusy(true);
                      setCalNotice('');
                      try {
                        const res = await apiRequest<any>('/api/grouping/calibration/pairs');
                        if (sessionRef.current !== reqSession) return;
                        const loaded = res.pairs || [];
                        setCalPairs(loaded);
                        setCalIndex(0);
                        setCalSweep(null);
                        if (loaded.length === 0) {
                          setCalNotice('No unlabeled face pairs available right now.');
                        }
                      } catch (err: any) {
                        if (sessionRef.current !== reqSession) return;
                        setCalNotice(err?.message || 'Could not load calibration pairs.');
                      } finally {
                        if (sessionRef.current === reqSession) setCalBusy(false);
                      }
                    }}
                  >
                    Load pairs
                  </button>
                  <button
                    type="button"
                    className="btn"
                    data-testid="ai-calibration-sweep"
                    disabled={!initialized || calBusy}
                    onClick={async () => {
                      if (!initialized) return;
                      const reqSession = sessionRef.current;
                      setCalBusy(true);
                      setCalNotice('');
                      try {
                        const res = await apiRequest<any>('/api/grouping/calibration/sweep', { method: 'POST' });
                        if (sessionRef.current !== reqSession) return;
                        setCalSweep(res);
                      } catch (err: any) {
                        if (sessionRef.current !== reqSession) return;
                        setCalNotice(err?.message || 'Could not run threshold sweep.');
                      } finally {
                        if (sessionRef.current === reqSession) setCalBusy(false);
                      }
                    }}
                  >
                    Run sweep
                  </button>
                  <button
                    type="button"
                    className="btn"
                    data-testid="ai-calibration-apply"
                    disabled={!initialized || calBusy || !calSweep?.recommended}
                    onClick={async () => {
                      if (!initialized || !calSweep?.recommended) return;
                      const reqSession = sessionRef.current;
                      setCalBusy(true);
                      try {
                        await apiRequest('/api/grouping/calibration/apply', {
                          method: 'POST',
                          body: JSON.stringify({ thresholds: calSweep.recommended.thresholds }),
                        });
                        if (sessionRef.current !== reqSession) return;
                        setCalNotice('Recommended grouping thresholds applied.');
                      } catch (err: any) {
                        if (sessionRef.current !== reqSession) return;
                        setCalNotice(err?.message || 'Could not apply thresholds.');
                      } finally {
                        if (sessionRef.current === reqSession) setCalBusy(false);
                      }
                    }}
                  >
                    Apply recommended thresholds
                  </button>
                  <button
                    type="button"
                    className="btn"
                    data-testid="ai-calibration-revert"
                    disabled={!initialized || calBusy}
                    onClick={async () => {
                      if (!initialized) return;
                      const reqSession = sessionRef.current;
                      setCalBusy(true);
                      try {
                        await apiRequest('/api/grouping/calibration/revert', { method: 'POST' });
                        if (sessionRef.current !== reqSession) return;
                        setCalSweep(null);
                        setCalNotice('Grouping thresholds reverted to defaults.');
                      } catch (err: any) {
                        if (sessionRef.current !== reqSession) return;
                        setCalNotice(err?.message || 'Could not revert thresholds.');
                      } finally {
                        if (sessionRef.current === reqSession) setCalBusy(false);
                      }
                    }}
                  >
                    Revert to defaults
                  </button>
                </div>
                {calPairs[calIndex] && (
                  <div data-testid="ai-calibration-pair" style={{ marginTop: 12 }}>
                    <div>Similarity {calPairs[calIndex].score} · {calPairs[calIndex].filename_a} vs {calPairs[calIndex].filename_b}</div>
                    <div style={{ display: 'flex', gap: 12, marginTop: 8 }}>
                      {calPairs[calIndex].crop_a && (
                        <img data-testid="ai-calibration-crop-a" src={assetUrl(profile, calPairs[calIndex].crop_a)} alt={calPairs[calIndex].filename_a} style={{ width: 72, height: 72, objectFit: 'cover', borderRadius: 8 }} />
                      )}
                      {calPairs[calIndex].crop_b && (
                        <img data-testid="ai-calibration-crop-b" src={assetUrl(profile, calPairs[calIndex].crop_b)} alt={calPairs[calIndex].filename_b} style={{ width: 72, height: 72, objectFit: 'cover', borderRadius: 8 }} />
                      )}
                    </div>
                    <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
                      {(['same', 'different', 'skip'] as const).map((label) => (
                        <button
                          key={label}
                          type="button"
                          className="btn"
                          data-testid={`ai-calibration-${label}`}
                          disabled={calBusy}
                          onClick={async () => {
                            if (calBusy) return;
                            const reqSession = sessionRef.current;
                            const pair = calPairs[calIndex];
                            setCalBusy(true);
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
                              if (sessionRef.current !== reqSession) return;
                              const nextIdx = calIndex + 1;
                              setCalIndex(nextIdx);
                              setCalNotice(
                                nextIdx >= calPairs.length
                                  ? 'All loaded pairs labeled. Click Run sweep to evaluate thresholds.'
                                  : ''
                              );
                            } catch (err: any) {
                              if (sessionRef.current !== reqSession) return;
                              setCalNotice(err?.message || 'Could not save calibration label.');
                            } finally {
                              if (sessionRef.current === reqSession) setCalBusy(false);
                            }
                          }}
                        >
                          {label === 'same' ? 'Same' : label === 'different' ? 'Different' : 'Skip'}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                {calNotice && (
                  <div data-testid="ai-calibration-notice" style={{ marginTop: 8 }}>{calNotice}</div>
                )}
                {calSweep?.recommended && (
                  <div data-testid="ai-calibration-metrics" style={{ marginTop: 12 }}>
                    Precision {calSweep.recommended.precision} · Recall {calSweep.recommended.recall} · F1 {calSweep.recommended.f1}
                    {' · '}False merges {calSweep.recommended.false_merges} · Missed pairs {calSweep.recommended.missed_pairs}
                  </div>
                )}
              </div>
              <ToggleRow
                checked={useVisionForFaces}
                testId="ai-face-review-checkbox"
                title="Multi-model Vision Review"
                subtitle="Checks up to 40 borderline face pairs during Auto Grouping, and can veto a weak merge"
                extra={(
                  <span className={`badge ${multiModelReady ? 'badge-green' : 'badge-warn'}`}>
                    {multiModelReady ? 'Ready' : visionRuntimeAvailable ? 'Needs Multi-model pack' : 'Runtime missing'}
                  </span>
                )}
                onChange={(next) => {
                  setUseVisionForFaces(next);
                  saveSettings({ use_vision_for_faces: next });
                }}
              />
            </div>

            {showReviewMode && (
              <div className="ai-review-block">
                <div className="ai-field-label">Grouping Vision Review Mode</div>
                <div
                  className="ai-review-presets"
                  role="radiogroup"
                  aria-label="Grouping Vision Review Mode"
                  data-testid="ai-review-mode-presets"
                >
                  {REVIEW_PRESETS.map((preset, idx) => (
                    <button
                      key={preset.id}
                      type="button"
                      role="radio"
                      aria-checked={reviewMode === preset.id}
                      tabIndex={reviewMode === preset.id ? 0 : -1}
                      data-testid={`ai-review-preset-${preset.id}`}
                      className={`glass-choice-card ai-review-preset ${reviewMode === preset.id ? 'is-selected' : ''}`}
                      onClick={() => selectReviewMode(preset.id)}
                      onKeyDown={(e) => {
                        if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft' && e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
                        e.preventDefault();
                        const delta = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : -1;
                        const next = REVIEW_PRESETS[(idx + delta + REVIEW_PRESETS.length) % REVIEW_PRESETS.length];
                        selectReviewMode(next.id);
                        const group = e.currentTarget.parentElement;
                        const buttons = group?.querySelectorAll<HTMLButtonElement>('[role="radio"]');
                        buttons?.[REVIEW_PRESETS.findIndex((p) => p.id === next.id)]?.focus();
                      }}
                    >
                      <span className="ai-review-preset-head">
                        <strong>{preset.title}</strong>
                        {preset.badge && <span className="badge badge-accent">{preset.badge}</span>}
                      </span>
                      <span>{preset.speed}</span>
                      <span>{preset.size}</span>
                      <span>{preset.accuracy}</span>
                    </button>
                  ))}
                </div>
                {!multiModelReady && (
                  <div className="ai-inline-warn" data-testid="ai-vision-pack-warning">
                    <div>
                      {!visionRuntimeAvailable && multiModelPack && !multiModelPack.ready
                        ? 'llama-server runtime is missing, and Multi-model weights are not installed yet. Download the pack now; Vision Review still needs the vHotpot runtime.'
                        : !visionRuntimeAvailable
                          ? 'llama-server runtime missing — install or reinstall vHotpot to enable Multi-model Vision Review.'
                          : 'Multi-model weights are not installed yet. Download the pack to activate Vision Review.'}
                    </div>
                    {multiModelPack && !multiModelPack.ready && renderInlinePackAction(multiModelPack, 'ai-download-vision-pack-btn')}
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="panel">
            <button
              type="button"
              className="btn-quiet ai-advanced-toggle"
              onClick={() => setShowAdvancedPipeline((v) => !v)}
            >
              {showAdvancedPipeline ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
              Advanced Face &amp; Hardware Pipeline
            </button>

            {showAdvancedPipeline && (
              <div className="ai-advanced-body">
                <div className="ai-toggle-stack">
                  <ToggleRow
                    checked={faceEnsembleEnabled}
                    title="SCRFD detector + ensemble"
                    subtitle="Uses the stronger detector and 512-D face embeddings"
                    onChange={(next) => {
                      setFaceEnsembleEnabled(next);
                      saveSettings({ face_ensemble_enabled: next });
                    }}
                  />
                  <ToggleRow
                    checked={enableRotatedDetection}
                    title="Tilted & angled faces"
                    subtitle="Detects ±40° and ±90° poses; slightly slower scan"
                    onChange={(next) => {
                      setEnableRotatedDetection(next);
                      saveSettings({ enable_rotated_face_detection: next });
                    }}
                  />
                  <ToggleRow
                    checked={enableTemporalTracklets}
                    title="Temporal face tracklets"
                    subtitle="Follows a face across nearby frames for stabler grouping"
                    onChange={(next) => {
                      setEnableTemporalTracklets(next);
                      saveSettings({ enable_temporal_tracklets: next });
                    }}
                  />
                  <ToggleRow
                    checked={enableAsnormGraph}
                    title="AS-Norm graph clustering"
                    subtitle="Calibrates match scores and blocks weak chain merges"
                    onChange={(next) => {
                      setEnableAsnormGraph(next);
                      saveSettings({ enable_asnorm_graph_clustering: next });
                    }}
                  />
                  <ToggleRow
                    checked={preferGpu}
                    title="Prefer GPU acceleration"
                    subtitle="Uses DirectML or CUDA when available, then falls back to CPU"
                    onChange={(next) => {
                      setPreferGpu(next);
                      saveSettings({ prefer_gpu: next });
                    }}
                  />
                </div>
                <button
                  type="button"
                  onClick={() =>
                    saveSettings(
                      {
                        face_ensemble_enabled: true,
                        filter_male_costars: true,
                        hide_male_costar_groups: false,
                        enable_rotated_face_detection: true,
                        enable_temporal_tracklets: true,
                        enable_asnorm_graph_clustering: true,
                        prefer_gpu: true,
                      },
                      'Advanced face & hardware pipeline reset to recommended defaults.',
                    )
                  }
                >
                  <RotateCcw size={13} /> Reset to recommended defaults
                </button>
              </div>
            )}
          </div>
        </div>
      )}

      {settingsTab === 'models' && (
        <div data-testid="ai-settings-panel-models">
          <div className="panel">
            <div className="ai-panel-head">
              <h3 className="ai-panel-title">PC Model Weights Folder</h3>
              <span className="ai-muted">
                Stored in folder: <strong>{formatBytes(installedModelsBytes)}</strong>
              </span>
            </div>
            <p className="ai-panel-lead">
              Verified weights in this folder are recognized automatically across both profiles without sharing catalogue data.
            </p>
            <div className="ai-folder-row">
              <input
                type="text"
                value={modelFolder}
                onChange={(e) => {
                  modelFolderDirtyRef.current = true;
                  setModelFolder(e.target.value);
                }}
                data-testid="ai-model-folder-input"
              />
              <button onClick={handleBrowseFolder}><Folder size={14} /> Browse</button>
              <button
                className="btn-primary"
                onClick={() => saveSettings({ model_folder: modelFolder }, 'Model folder saved.')}
                data-testid="ai-model-folder-save"
              >
                Save path
              </button>
              <button onClick={handleOpenModelFolder} title="Open model folder in Windows Explorer">
                <FolderOpen size={14} /> Open folder
              </button>
              {isCustomFolder && (
                <button
                  onClick={() => saveSettings({ reset_model_folder: true }, 'Reset to default model folder.')}
                  title="Reset to default vHotpot models folder"
                >
                  <RotateCcw size={13} /> Reset default
                </button>
              )}
            </div>
            <div className="ai-update-controls">
              <div>
                <ToggleRow
                  checked={autoCheckUpdates}
                  testId="ai-auto-check-updates-checkbox"
                  title="Check for model updates every 24 hours"
                  subtitle="Looks for newer weights without changing the catalogue"
                  onChange={(next) => {
                    setAutoCheckUpdates(next);
                    void saveSettings({ auto_check_model_updates: next });
                  }}
                />
                <div className="ai-muted">
                  Last checked:{' '}
                  {lastUpdateCheckAt ? new Date(lastUpdateCheckAt * 1000).toLocaleString() : 'Never checked'}
                </div>
              </div>
              <div className="ai-inline-actions">
                <button
                  onClick={() => handleCheckUpdates(false)}
                  disabled={checkingUpdates}
                  data-testid="ai-check-updates-btn"
                >
                  <RefreshCw size={13} /> {checkingUpdates ? 'Checking…' : 'Check for updates'}
                </button>
                {updatesAvailableCount > 0 && (
                  <button
                    className="btn-primary"
                    onClick={handleApplyAllUpdates}
                    disabled={applyingUpdates}
                    data-testid="ai-apply-all-updates-btn"
                  >
                    <Download size={13} />{' '}
                    {applyingUpdates ? 'Applying…' : `Download & apply all (${updatesAvailableCount})`}
                  </button>
                )}
              </div>
            </div>
          </div>

          <div className="ai-packs-head">
            <h2>Local Model Packs ({visiblePacks.length})</h2>
            <SegmentedGlass role="tablist" aria-label="Filter model packs">
              {([
                ['all', 'All'],
                ['tagging', 'Tagging'],
                ['face', 'Face AI'],
                ['installed', 'Installed'],
              ] as Array<[PackFilter, string]>).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  className={packFilter === id ? 'is-active' : ''}
                  onClick={() => setPackFilter(id)}
                >
                  {label}
                </button>
              ))}
            </SegmentedGlass>
          </div>

          <div className="ai-pack-list">
            {visiblePacks.map((pack) => {
              const dl = downloads[pack.id];
              const { state, activeDl } = resolvePackState(pack, dl);
              const isTaggerPack = pack.family === 'tagger' || pack.family === 'vision_review';
              const isActiveTagger = isTaggerPack && selectedTagger === pack.id;
              const isMultiModel = pack.id === 'multi-model-vision';
              const eta = activeDl && state === 'Downloading' && dl
                ? formatEta(Math.max(0, dl.bytes_total - dl.bytes_received), dl.speed_bps)
                : '';

              return (
                <div key={pack.id} className="panel ai-pack-row">
                  <div className="ai-pack-main">
                    <div className="ai-pack-copy">
                      <div className="ai-badge-row">
                        <strong>{pack.name}</strong>
                        <span className={`badge ${state === 'Ready' ? 'badge-green' : state === 'Failed' ? 'badge-danger' : state === 'Paused' ? 'badge-warn' : ''}`}>
                          {state}
                        </span>
                        {isActiveTagger && <span className="badge badge-accent">Active</span>}
                        {pack.is_included || pack.source_location === 'bundled' ? (
                          <span className="badge">
                            {pack.source_location === 'override' ? 'Included (Updated)' : 'Included'}
                          </span>
                        ) : (
                          <span className="badge">Downloadable</span>
                        )}
                        {pack.deprecated && <span className="badge badge-warn">Legacy</span>}
                        {pack.tagger_category === 'adult' && (
                          <span className="badge badge-accent">Adult Movie</span>
                        )}
                        {isMultiModel && (
                          <span className={`badge ${visionRuntimeAvailable ? 'badge-green' : 'badge-danger'}`}>
                            {visionRuntimeAvailable ? 'Runtime: llama-server ready' : 'Runtime: llama-server missing'}
                          </span>
                        )}
                        {pack.remote_status === 'up_to_date' && <span className="badge badge-green">Up to date</span>}
                        {pack.remote_status === 'unreachable' && <span className="badge badge-warn">Check failed</span>}
                        {pack.update_available && <span className="badge badge-warn">Update available</span>}
                      </div>
                      <div className="ai-pack-purpose">{pack.purpose}</div>
                      <div className="ai-pack-meta">
                        {formatBytes(pack.total_download_bytes)} · ~{pack.approx_disk_mb} MB disk · ~{(pack.approx_vram_mb / 1024).toFixed(1)} GB VRAM · {pack.license_name}
                      </div>
                      {pack.update_available && pack.update_reason && (
                        <div className="ai-warn-text">{pack.update_reason}</div>
                      )}
                    </div>

                    <div className="ai-pack-actions">
                      {isTaggerPack && pack.ready && !isActiveTagger && !activeDl && (
                        <button
                          onClick={() => saveSettings({ selected_tagger: pack.id }, `Switched active tagger to ${pack.name}.`)}
                        >
                          Use as active tagger
                        </button>
                      )}
                      {!activeDl && (!pack.ready || state !== 'Ready' || pack.update_available) && (
                        <button className="btn-primary" onClick={() => handleDownloadAction(pack.id, 'download')}>
                          {state === 'Paused' ? <Play size={13} /> : state === 'Failed' ? <RefreshCw size={13} /> : <Download size={13} />}
                          {state === 'Paused' ? 'Resume' : state === 'Failed' ? 'Retry' : pack.update_available ? 'Download & apply update' : 'Download'}
                        </button>
                      )}
                      {activeDl && (
                        <>
                          <button onClick={() => handleDownloadAction(pack.id, 'pause')}><Pause size={13} /> Pause</button>
                          <button className="btn-danger" onClick={() => handleDownloadAction(pack.id, 'cancel')}><Square size={13} /> Cancel</button>
                        </>
                      )}
                      {state === 'Paused' && (
                        <button className="btn-danger" onClick={() => handleDownloadAction(pack.id, 'cancel')}>Cancel</button>
                      )}
                      {!activeDl && pack.can_uninstall && (
                        confirmRemovePackId === pack.id ? (
                          <>
                            <button className="btn-danger" onClick={() => handleUninstallPack(pack)}>
                              Confirm {pack.source_location === 'override' ? 'revert' : 'remove'}
                            </button>
                            <button onClick={() => setConfirmRemovePackId(null)}>Cancel</button>
                          </>
                        ) : (
                          <button
                            onClick={() => setConfirmRemovePackId(pack.id)}
                            title={pack.source_location === 'override' ? 'Delete downloaded update and revert to bundled weights' : 'Remove downloaded weights to free disk space'}
                          >
                            <Trash2 size={12} /> {pack.source_location === 'override' ? 'Revert to bundled' : 'Remove'}
                          </button>
                        )
                      )}
                    </div>
                  </div>

                  {(activeDl || state === 'Paused' || (state === 'Failed' && dl?.error)) && dl && (
                    <div className="ai-pack-progress">
                      <div className="ai-pack-progress-meta">
                        <span>
                          {dl.current_file ? `${dl.current_file} (${dl.file_index}/${dl.file_count})` : state}
                          {state === 'Downloading' && dl.speed_bps > 0 ? ` · ${formatBytes(dl.speed_bps)}/s` : ''}
                          {eta ? ` · ${eta}` : ''}
                        </span>
                        <span>
                          {formatBytes(dl.bytes_received)} / {formatBytes(dl.bytes_total)} (<AnimatedNumber value={Number(dl.percent.toFixed(1))} format={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }} suffix="%" />)
                        </span>
                      </div>
                      <div className="progress-track">
                        <ProgressFill value={Math.min(100, dl.percent)} />
                      </div>
                      {dl.error && <div className="ai-danger-text">{dl.error}</div>}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
      </div>
      {(notice || error) && (
        <div className="ai-toast-region" data-testid="ai-toast-region">
          {notice && (
            <div className="panel panel-notice" role="status">
              <span>{notice}</span>
              <button
                type="button"
                className="btn-quiet"
                aria-label="Dismiss message"
                onClick={() => setNotice('')}
              >
                <X size={14} />
              </button>
            </div>
          )}
          {error && (
            <div className="panel panel-danger" role="alert">
              <span>{error}</span>
              <button
                type="button"
                className="btn-quiet"
                aria-label="Dismiss message"
                onClick={() => setError('')}
              >
                <X size={14} />
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
