import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle, CheckCircle2, ChevronDown, ChevronRight, Cpu, Download, Folder, FolderOpen,
  Info, Pause, Play, RefreshCw, RotateCcw, Sparkles, Square, Trash2,
} from 'lucide-react';
import { apiRequest, formatBytes, pickFolderNative } from '../api/client';
import { invalidateProfileCache } from '../api/cache';
import type { DownloadStatus, FaceEnsembleStack, ModelPack, ProfileId, SourceFolder } from '../types';

interface AISettingsViewProps {
  profile: ProfileId;
  epoch: number;
  sources: SourceFolder[];
  downloadUpdates: Record<string, DownloadStatus>;
}

type PackFilter = 'all' | 'tagging' | 'face' | 'installed';

function formatEta(bytesRemaining: number, speedBps: number): string {
  if (!speedBps || speedBps <= 1024 || bytesRemaining <= 0) return '';
  const sec = Math.max(1, Math.round(bytesRemaining / speedBps));
  if (sec < 60) return `~${sec}s left`;
  if (sec < 3600) return `~${Math.floor(sec / 60)}m ${sec % 60}s left`;
  return `~${Math.floor(sec / 3600)}h ${Math.floor((sec % 3600) / 60)}m left`;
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
  const [reviewMode, setReviewMode] = useState<'selective' | 'qwen_only' | 'full_review'>('selective');
  const [useVisionForFaces, setUseVisionForFaces] = useState(true);
  const [preferGpu, setPreferGpu] = useState(true);
  const [faceEnsembleEnabled, setFaceEnsembleEnabled] = useState(true);
  const [filterMaleCostars, setFilterMaleCostars] = useState(true);
  const [hideMaleCostarGroups, setHideMaleCostarGroups] = useState(false);
  const [enableRotatedDetection, setEnableRotatedDetection] = useState(true);
  const [enableTemporalTracklets, setEnableTemporalTracklets] = useState(true);
  const [enableAsnormGraph, setEnableAsnormGraph] = useState(true);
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
  const [packFilter, setPackFilter] = useState<PackFilter>('all');
  const [confirmRemovePackId, setConfirmRemovePackId] = useState<string | null>(null);

  const autoCheckedRef = useRef<string>('');
  const modelFolderDirtyRef = useRef<boolean>(false);
  const hydratedCompletionRef = useRef<Record<string, string>>({});
  const lastServerSnapshotRef = useRef<any | null>(null);

  // Analysis preview & scope controls
  const [scope, setScope] = useState<'all' | 'source'>('all');
  const [scopeSourceId, setScopeSourceId] = useState<string>('');
  const [includePrev, setIncludePrev] = useState(false);
  const [preview, setPreview] = useState<any | null>(null);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');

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
    const res = await apiRequest<any>('/api/ai/settings', signal ? { signal } : undefined);
    if (signal?.aborted) return;
    applyServerSnapshot(res, preserveFolderDraft);
    setInitialized(true);

    const sessionKey = `${profile}:${epoch}`;
    if (res.auto_check_due && autoCheckedRef.current !== sessionKey) {
      autoCheckedRef.current = sessionKey;
      handleCheckUpdates(true).catch(() => {});
    }
  };

  useEffect(() => {
    const ac = new AbortController();
    setInitialized(false);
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
    setError('');
    setNotice('');
    try {
      const res = await apiRequest<any>('/api/ai/settings', {
        method: 'PUT',
        body: JSON.stringify(patch),
      });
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
      if (lastServerSnapshotRef.current) {
        applyServerSnapshot(lastServerSnapshotRef.current, true);
      }
      setError(err?.message || 'Failed to save AI settings');
    }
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

  const handlePreviewAnalysis = async () => {
    setError('');
    if (scope === 'source' && !scopeSourceId) {
      setError('Select a source folder before previewing analysis.');
      return;
    }
    try {
      const res = await apiRequest<any>('/api/ai/analysis/preview', {
        method: 'POST',
        body: JSON.stringify({
          scope,
          source_id: scope === 'source' && scopeSourceId ? Number(scopeSourceId) : null,
          include_previously_analyzed: includePrev,
        }),
      });
      setPreview(res);
    } catch (err: any) {
      setError(err?.message || 'Preview failed');
    }
  };

  const handleRunAnalysis = async () => {
    setError('');
    setNotice('');
    if (scope === 'source' && !scopeSourceId) {
      setError('Select a source folder before running analysis.');
      return;
    }
    try {
      await apiRequest('/api/ai/analysis/run', {
        method: 'POST',
        body: JSON.stringify({
          scope,
          source_id: scope === 'source' && scopeSourceId ? Number(scopeSourceId) : null,
          include_previously_analyzed: includePrev,
        }),
      });
      setNotice('Catalogue analysis started with the active local model.');
    } catch (err: any) {
      setError(err?.message || 'Analysis could not start');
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

  return (
    <div className="content-scroll">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: 14, flexWrap: 'wrap', gap: 10 }}>
        <div>
          <h1>AI Settings</h1>
          <div style={{ color: 'var(--text-secondary)', fontSize: 13 }}>
            Local models for folder scanning follow-up, face scanning, actress grouping, and video auto-tagging
          </div>
        </div>
        <button onClick={handleRefresh}><RefreshCw size={14} /> Refresh models</button>
      </div>

      {notice && <div className="panel panel-notice">{notice}</div>}
      {error && <div className="panel panel-danger">{error}</div>}

      <div className="panel" data-testid="ai-feature-pipeline-overview">
        <h3 style={{ marginTop: 0, marginBottom: 8 }}>How each feature uses these settings</h3>
        <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.5 }}>
          <div><strong>Folder Scanning</strong> does not run AI models. Incremental scan adds new or changed videos, refreshes sidecars and filename tags, and relinks a moved or renamed file when one surviving copy uniquely matches size and quick hash. Full rescan then re-analyzes tags with the active tagger.</div>
          <div style={{ marginTop: 6 }}><strong>Face Scanning</strong> detects faces and stores embeddings with SCRFD or YuNet plus SFace and ArcFace. It does not call Vision Review. If no video needed a new scan, grouping is left to Auto-Group.</div>
          <div style={{ marginTop: 6 }}><strong>Actress Auto Grouping</strong> clusters saved faces with AS-Norm and graph constraints. When Vision Review is on and the pack is ready, it checks at most 40 borderline pairs and only adds a merge on a confident match.</div>
          <div style={{ marginTop: 6 }}><strong>Auto Tagging</strong> uses the active tagger below. CLIP ViT-B/32 is the default for general scenes. Adult catalogues work best with StashTag plus CLIP, or Adult-content ViT when StashTag is not installed. The 3-step vision pack is optional review tagging, not the bulk default.</div>
        </div>
      </div>

      {/* Section 1: Model Storage & Updates */}
      <div className="panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
          <h3 style={{ margin: 0 }}>PC Model Weights Folder</h3>
          <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            Stored in folder: <strong>{formatBytes(installedModelsBytes)}</strong>
          </span>
        </div>
        <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 0 }}>
          Verified weights in this folder are recognized automatically across both profiles without sharing catalogue data.
        </p>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <input
            type="text"
            value={modelFolder}
            onChange={(e) => {
              modelFolderDirtyRef.current = true;
              setModelFolder(e.target.value);
            }}
            data-testid="ai-model-folder-input"
            style={{ flex: '1 1 280px' }}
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
              title="Reset to default GFramekeep models folder"
            >
              <RotateCcw size={13} /> Reset default
            </button>
          )}
        </div>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: 10,
            flexWrap: 'wrap',
            marginTop: 12,
            paddingTop: 10,
            borderTop: '1px solid var(--border-subtle)',
          }}
        >
          <div>
            <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={autoCheckUpdates}
                onChange={(e) => saveSettings({ auto_check_model_updates: e.target.checked })}
                data-testid="ai-auto-check-updates-checkbox"
              />
              <span>Automatically check for AI model updates every 24 hours</span>
            </label>
            <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 2 }}>
              Last checked:{' '}
              {lastUpdateCheckAt ? new Date(lastUpdateCheckAt * 1000).toLocaleString() : 'Never checked'}
            </div>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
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

      {/* Section 2: Hardware & Recommended Setup */}
      {hardware && (
        <div className="panel">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 8 }}>
            <h3 style={{ display: 'flex', alignItems: 'center', gap: 8, margin: 0 }}>
              <Cpu size={17} /> Detected Hardware &amp; Recommended Setup
            </h3>
            {hardware.recommended_pack && (
              <button
                onClick={() =>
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
                  )
                }
              >
                <Sparkles size={13} /> Apply recommended setup
              </button>
            )}
          </div>
          <div style={{ fontSize: 13, marginBottom: 8 }}>
            {hardware.gpus?.length > 0 ? (
              hardware.gpus.map((g: any, idx: number) => (
                <div key={idx}>
                  GPU: <strong>{g.name}</strong> ({(g.vram_total_mb / 1024).toFixed(1)} GB VRAM total, {(g.vram_free_mb / 1024).toFixed(1)} GB free)
                </div>
              ))
            ) : (
              <div>GPU: <strong>No NVIDIA CUDA GPU detected</strong> (DirectML / CPU lightweight ONNX mode available)</div>
            )}
            <div>
              System RAM: <strong>{(hardware.system_ram_total_mb / 1024).toFixed(1)} GB</strong> ·{' '}
              Free disk on model drive: <strong>{(hardware.model_disk_free_mb / 1024).toFixed(1)} GB</strong>
            </div>
          </div>
          <div className="badge badge-green" style={{ whiteSpace: 'normal', padding: '6px 10px', lineHeight: 1.4 }}>
            {hardware.recommendation_note}
          </div>
        </div>
      )}

      {/* Section 3: Auto-Tagging & Multi-Model Vision Review */}
      <div className="panel">
        <h3 style={{ marginBottom: 10 }}>Video Auto-Tagging</h3>

        <div style={{ marginBottom: 12 }}>
          <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 6 }}>Auto-Tagging Style</div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 10 }}>
            <button
              type="button"
              data-testid="tagging-mode-general-btn"
              className={`glass-choice-card ${!isAdultSelected && !isReviewSelected ? 'is-selected' : ''}`}
              onClick={() => {
                setSelectedTagger('clip-vit-b32');
                saveSettings({ selected_tagger: 'clip-vit-b32' });
              }}
            >
              <strong style={{ fontSize: 13 }}>Standard Tagging (CLIP ViT-B/32)</strong>
              <span style={{ fontSize: 11.5, color: 'var(--text-secondary)', fontWeight: 400 }}>
                Included · Fast scene, setting, attire, POV, lingerie, and production style keywords.
              </span>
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
              <strong style={{ fontSize: 13 }}>Adult-Movie Auto-Tagging</strong>
              <span style={{ fontSize: 11.5, color: 'var(--text-secondary)', fontWeight: 400 }}>
                StashTag 28 acts/positions plus CLIP, or Adult-Content ViT for Explicit/Suggestive/General.
              </span>
            </button>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 14 }}>
          <label>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>Active Local Tagging Model</div>
            <select
              value={selectedTagger}
              data-testid="ai-tagger-select"
              onChange={(e) => {
                setSelectedTagger(e.target.value);
                saveSettings({ selected_tagger: e.target.value });
              }}
              style={{ width: '100%' }}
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
              <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 4 }}>
                {activePack.purpose}
              </div>
            )}
          </label>

        </div>

        {isAdultOnnx && (
          <label style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 12 }} data-testid="combine-adult-clip-row">
            <input
              type="checkbox"
              checked={combineAdultWithClip}
              data-testid="ai-combine-adult-clip-checkbox"
              onChange={(e) => {
                setCombineAdultWithClip(e.target.checked);
                saveSettings({ combine_adult_with_clip: e.target.checked });
              }}
            />
            <span>
              Also pair with bundled CLIP ViT-B/32 for scene, attire &amp; production tags (logged in models used)
            </span>
          </label>
        )}

        {/* Clear Explanation of Multi-Model Vision Review */}
        <div className="glass-well" style={{ marginTop: 12, fontSize: 12.5, lineHeight: 1.5 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600, marginBottom: 4 }}>
            <Info size={14} /> What is Multi-Model Vision Review &amp; when should I use it?
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            Runs up to three local multimodal vision LLMs <strong>one at a time</strong> via <code>llama-server</code> (peak ~10.5 GB VRAM, ~17.4 GB disk):{' '}
            <strong>Qwen2.5-VL 7B</strong> goes first, <strong>MiniCPM-V 4.5</strong> reviews uncertain or borderline results, and{' '}
            <strong>Qwen3.5-9B</strong> breaks disagreements. Use it for{' '}
            <strong>2×2 multi-pose face-match verification</strong> during Auto Grouping, not Face Scan.
          </div>
          <div style={{ color: 'var(--text-secondary)', marginTop: 4 }}>
            <strong>Best used for:</strong> A second opinion on borderline face pairs on 20–32 GB GPUs in{' '}
            <em>Selective review</em> mode. For bulk tagging, use <strong>StashTag</strong> plus <strong>CLIP ViT-B/32</strong> for adult catalogues, or CLIP alone for general scenes.
          </div>
        </div>

        {readiness && (
          <div style={{ marginTop: 12, display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }} data-testid="ai-readiness-banner">
            {readiness.ready ? (
              <span className="badge badge-green"><CheckCircle2 size={13} /> &nbsp;Active model ready: {readiness.model_name} ({readiness.review_mode})</span>
            ) : (
              <>
                <span className="badge badge-danger"><AlertCircle size={13} /> &nbsp;Not ready: {readiness.reasons?.join('; ')}</span>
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
              </>
            )}
          </div>
        )}
      </div>

      {/* Section 4: Face AI & Actress Grouping Pipeline */}
      <div className="panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
          <h3 style={{ margin: 0 }}>Face AI &amp; Actress Grouping Pipeline</h3>
          {faceStack ? (
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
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

        <div className="glass-well" style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 12, lineHeight: 1.45 }}>
          <strong>How grouping works:</strong> 1) Detect faces (SCRFD-10GF / YuNet) → 2) Filter occluded faces &amp; prioritize female leads (age-free) →{' '}
          3) Extract normalized embeddings ({faceStack ? faceStack.backbones.join(' + ') : 'ArcFace W600K + SFace'}) →{' '}
          4) Group with AS-Norm calibration, graph constraints, and optional folder/filename clues
          {useVisionForFaces ? ' → 5) Borderline pairs reviewed via Multi-model 2×2 montages (when installed).' : '.'}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 8, fontSize: 13 }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <input
              type="checkbox"
              checked={filterMaleCostars}
              onChange={(e) => {
                setFilterMaleCostars(e.target.checked);
                saveSettings({ filter_male_costars: e.target.checked });
              }}
            />
            <span>Prioritize female actress over male co-stars (age-free presentation filter)</span>
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <input
              type="checkbox"
              checked={hideMaleCostarGroups}
              onChange={(e) => {
                setHideMaleCostarGroups(e.target.checked);
                saveSettings({ hide_male_costar_groups: e.target.checked });
              }}
            />
            <span>Hide unnamed 0-video male co-star cards in Actresses</span>
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <input
              type="checkbox"
              checked={useVisionForFaces}
              data-testid="ai-face-review-checkbox"
              onChange={(e) => {
                setUseVisionForFaces(e.target.checked);
                saveSettings({ use_vision_for_faces: e.target.checked });
              }}
            />
            <span>Use Multi-model Vision Review (2×2 multi-pose montages) for borderline face matches</span>
            <span className={`badge ${multiModelReady ? 'badge-green' : 'badge-warn'}`} style={{ fontSize: 10.5 }}>
              {multiModelReady ? 'Ready' : visionRuntimeAvailable ? 'Needs Multi-model pack' : 'Runtime missing'}
            </span>
          </label>
          {showReviewMode && (
            <label>
              <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>
                Grouping Vision Review Mode
              </div>
              <select
                value={reviewMode}
                data-testid="ai-review-mode-select"
                onChange={(e) => {
                  const m = e.target.value as 'selective' | 'qwen_only' | 'full_review';
                  setReviewMode(m);
                  saveSettings({ review_mode: m });
                }}
                style={{ width: '100%' }}
              >
                <option value="selective">Selective review (Default — escalate on uncertainty/disagreement)</option>
                <option value="qwen_only">Qwen-only (Qwen2.5-VL 7B only · smaller ~6 GB download)</option>
                <option value="full_review">Full review (All 3 models sequentially on every item)</option>
              </select>
              {!multiModelReady && (
                <div style={{ fontSize: 11.5, color: 'var(--warn-700, #9a6700)', marginTop: 4 }}>
                  {!visionRuntimeAvailable
                    ? 'llama-server runtime missing — install/reinstall GFramekeep to enable Multi-model Vision Review.'
                    : 'Multi-model weights not installed yet — download the pack below to activate VLM review.'}
                </div>
              )}
            </label>
          )}
        </div>

        {/* Collapsible Advanced Face & Hardware Pipeline */}
        <div style={{ marginTop: 12, paddingTop: 10, borderTop: '1px solid var(--border-subtle)' }}>
          <button
            type="button"
            className="btn-quiet"
            onClick={() => setShowAdvancedPipeline((v) => !v)}
            style={{ padding: '4px 0', fontSize: 12.5, fontWeight: 600 }}
          >
            {showAdvancedPipeline ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
            Advanced Face &amp; Hardware Pipeline
          </button>

          {showAdvancedPipeline && (
            <div style={{ marginTop: 10 }}>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 8, fontSize: 13 }}>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <input
                    type="checkbox"
                    checked={faceEnsembleEnabled}
                    onChange={(e) => {
                      setFaceEnsembleEnabled(e.target.checked);
                      saveSettings({ face_ensemble_enabled: e.target.checked });
                    }}
                  />
                  <span>SCRFD-10GF detector + 512-D ensemble</span>
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <input
                    type="checkbox"
                    checked={enableRotatedDetection}
                    onChange={(e) => {
                      setEnableRotatedDetection(e.target.checked);
                      saveSettings({ enable_rotated_face_detection: e.target.checked });
                    }}
                  />
                  <span>Tilted/reclining face detection (±40° / ±90°)</span>
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <input
                    type="checkbox"
                    checked={enableTemporalTracklets}
                    onChange={(e) => {
                      setEnableTemporalTracklets(e.target.checked);
                      saveSettings({ enable_temporal_tracklets: e.target.checked });
                    }}
                  />
                  <span>Temporal micro-burst face tracklets</span>
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <input
                    type="checkbox"
                    checked={enableAsnormGraph}
                    onChange={(e) => {
                      setEnableAsnormGraph(e.target.checked);
                      saveSettings({ enable_asnorm_graph_clustering: e.target.checked });
                    }}
                  />
                  <span>AS-Norm calibration &amp; graph clustering</span>
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <input
                    type="checkbox"
                    checked={preferGpu}
                    onChange={(e) => {
                      setPreferGpu(e.target.checked);
                      saveSettings({ prefer_gpu: e.target.checked });
                    }}
                  />
                  <span>Prefer GPU / DirectML acceleration</span>
                </label>
              </div>
              <div style={{ marginTop: 10 }}>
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
            </div>
          )}
        </div>
      </div>

      {/* Section 5: Catalogue Analysis */}
      <div className="panel">
        <h3 style={{ marginBottom: 10 }}>Catalogue Analysis</h3>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center', marginBottom: 10 }}>
          <select value={scope} onChange={(e) => { setScope(e.target.value as 'all' | 'source'); setPreview(null); }}>
            <option value="all">Entire active profile catalogue</option>
            <option value="source">Specific source folder</option>
          </select>
          {scope === 'source' && (
            <select value={scopeSourceId} onChange={(e) => { setScopeSourceId(e.target.value); setPreview(null); }}>
              <option value="">Choose folder…</option>
              {sources.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
            </select>
          )}
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 7, cursor: 'pointer' }}>
            <input type="checkbox" className="checkbox-native" checked={includePrev} onChange={(e) => { setIncludePrev(e.target.checked); setPreview(null); }} />
            Include previously analyzed files
          </label>
          <button
            onClick={handlePreviewAnalysis}
            disabled={scope === 'source' && !scopeSourceId}
            data-testid="preview-analysis-btn"
          >
            Preview analysis
          </button>
          <button
            className="btn-primary"
            onClick={handleRunAnalysis}
            disabled={!readiness?.ready || (scope === 'source' && !scopeSourceId)}
            data-testid="run-analysis-btn"
          >
            <Sparkles size={14} /> Analyze existing catalogue
          </button>
        </div>
        {scope === 'source' && !scopeSourceId && (
          <div style={{ fontSize: 12, color: 'var(--warn-700, #9a6700)', marginBottom: 8 }}>
            Select a folder above to preview or analyze just that source.
          </div>
        )}

        {preview && (
          <div className="glass-well" style={{ fontSize: 13 }} data-testid="analysis-preview-box">
            <div><strong>Scope:</strong> {preview.scope} · <strong>Videos to analyze:</strong> {preview.video_count}</div>
            <div><strong>Active model / mode:</strong> {preview.model_name} ({preview.review_mode})</div>
            <div><strong>Previously analyzed by this model:</strong> {preview.previously_analyzed_count} (included: {preview.include_previously_analyzed ? 'Yes' : 'No'})</div>
            <div style={{ marginTop: 4 }}>
              <strong>Readiness:</strong>{' '}
              {preview.ready ? (
                <span className="badge badge-green">Ready — will invoke {preview.model_name}</span>
              ) : (
                <span className="badge badge-danger">Blocked — {preview.reasons?.join('; ')} (no silent fallback)</span>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Section 6: Local Model Packs with Filter Pills */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
        <h2 style={{ margin: 0 }}>Local Model Packs ({visiblePacks.length})</h2>
        <div className="segmented-glass" role="tablist" aria-label="Filter model packs">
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
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        {visiblePacks.map((pack) => {
          const dl = downloads[pack.id];
          const dlIsActive = dl && (dl.state === 'Connecting' || dl.state === 'Downloading' || dl.state === 'Verifying' || dl.state === 'Paused' || dl.state === 'Failed');
          const state = dlIsActive
            ? dl.state
            : (dl?.state === 'Ready' && !pack.ready ? pack.state : (dl?.state && dl.state !== 'Not Installed' ? dl.state : pack.state));
          const activeDl = state === 'Connecting' || state === 'Downloading' || state === 'Verifying';
          const isTaggerPack = pack.family === 'tagger' || pack.family === 'vision_review';
          const isActiveTagger = isTaggerPack && selectedTagger === pack.id;
          const isMultiModel = pack.id === 'multi-model-vision';
          const eta = activeDl && state === 'Downloading' && dl
            ? formatEta(Math.max(0, dl.bytes_total - dl.bytes_received), dl.speed_bps)
            : '';

          return (
            <div key={pack.id} className="panel" style={{ marginBottom: 0 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12, flexWrap: 'wrap' }}>
                <div style={{ flex: '1 1 380px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <strong style={{ fontSize: 15 }}>{pack.name}</strong>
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
                  <div style={{ fontSize: 13, marginTop: 4 }}>{pack.purpose}</div>
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 2 }}>
                    <strong>Best for:</strong> {pack.best_use_case}
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 6, fontSize: 11.5, color: 'var(--text-muted)' }}>
                    <span>Tasks: {pack.tasks.join(', ')}</span> ·{' '}
                    <span>Size: {formatBytes(pack.total_download_bytes)}</span> ·{' '}
                    <span>Disk: ~{pack.approx_disk_mb} MB</span> ·{' '}
                    <span>VRAM: ~{(pack.approx_vram_mb / 1024).toFixed(1)} GB</span> ·{' '}
                    <span>License: {pack.license_name}</span>
                  </div>
                  {pack.update_available && pack.update_reason && (
                    <div style={{ fontSize: 12, color: 'var(--warn-700, #9a6700)', marginTop: 4 }}>
                      {pack.update_reason}
                    </div>
                  )}
                </div>

                <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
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
                <div style={{ marginTop: 10 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: 'var(--text-secondary)', marginBottom: 4, flexWrap: 'wrap', gap: 6 }}>
                    <span>
                      {dl.current_file ? `${dl.current_file} (${dl.file_index}/${dl.file_count})` : state}
                      {state === 'Downloading' && dl.speed_bps > 0 ? ` · ${formatBytes(dl.speed_bps)}/s` : ''}
                      {eta ? ` · ${eta}` : ''}
                    </span>
                    <span>
                      {formatBytes(dl.bytes_received)} / {formatBytes(dl.bytes_total)} ({dl.percent.toFixed(1)}%)
                    </span>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${Math.min(100, dl.percent)}%` }} />
                  </div>
                  {dl.error && <div style={{ fontSize: 12, color: 'var(--danger-700)', marginTop: 4 }}>{dl.error}</div>}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
