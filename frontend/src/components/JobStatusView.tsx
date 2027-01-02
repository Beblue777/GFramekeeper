import React, { useMemo, useState } from 'react';
import { Activity, CheckCircle2, Clock, RefreshCw, Trash2, X, XCircle } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { JobRecord, ProfileId } from '../types';
import { AnimatedNumber } from './AnimatedNumber';
import { ProgressFill } from './ProgressFill';
import { SegmentedGlass } from './SegmentedGlass';

interface JobStatusViewProps {
  profile: ProfileId;
  jobs: JobRecord[];
  onRefresh: () => void;
}

const JOB_TITLES: Record<string, string> = {
  face_auto_group: 'Auto-Group Saved Faces',
  face_scan_folder: 'Face Scan (Folder)',
  face_scan_new: 'Face Scan (New Videos)',
  catalogue_analysis: 'AI Catalogue Analysis',
  auto_group_faces: 'Auto-Group Saved Faces',
  scan_faces_folder: 'Face Scan (Folder)',
  scan_faces_new: 'Face Scan (New Videos)',
  scan_incremental: 'Scan New / Changed Videos',
  scan_full: 'Full Scan and Analyze',
  ai_catalogue_analysis: 'AI Catalogue Analysis',
  bulk_sheets: 'Bulk Screenshot Sheets',
  bulk_stills: 'Bulk Stills / Covers',
  thumbnail_refresh: 'Refresh Thumbnails',
  duplicate_index: 'Duplicate Indexing',
  check_model_updates: 'Check Model Updates',
};

function friendlyJobTitle(jobType: string): string {
  return JOB_TITLES[jobType] || jobType.replace(/_/g, ' ').replace(/\b\w/g, (m) => m.toUpperCase());
}

function formatElapsed(startedAt: number, finishedAt?: number | null): string {
  const end = finishedAt ?? Date.now() / 1000;
  const secs = Math.max(0, Math.round(end - startedAt));
  if (secs < 60) return `${secs}s`;
  if (secs < 3600) return `${Math.floor(secs / 60)}m ${secs % 60}s`;
  return `${Math.floor(secs / 3600)}h ${Math.floor((secs % 3600) / 60)}m`;
}

function formatTime(epochSec: number): string {
  try {
    return new Date(epochSec * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  } catch {
    return '';
  }
}

export const JobStatusView: React.FC<JobStatusViewProps> = ({ profile, jobs, onRefresh }) => {
  const [filter, setFilter] = useState<'all' | 'completed' | 'failed'>('all');
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [clearing, setClearing] = useState(false);
  const [cancellingId, setCancellingId] = useState<string | null>(null);
  const [dismissingId, setDismissingId] = useState<string | null>(null);
  const [queueBusy, setQueueBusy] = useState(false);
  const [queueNotice, setQueueNotice] = useState('');

  const activeJobs = useMemo(
    () => jobs.filter((j) => j.status === 'running' || j.status === 'queued'),
    [jobs],
  );
  const allFinishedJobs = useMemo(
    () => jobs.filter((j) => j.status !== 'running' && j.status !== 'queued'),
    [jobs],
  );
  const filteredFinishedJobs = useMemo(() => {
    if (filter === 'completed') return allFinishedJobs.filter((j) => j.status === 'completed');
    if (filter === 'failed') {
      return allFinishedJobs.filter((j) => j.status === 'failed' || j.status === 'cancelled');
    }
    return allFinishedJobs;
  }, [allFinishedJobs, filter]);

  const completedCount = allFinishedJobs.filter((j) => j.status === 'completed').length;
  const failedCount = allFinishedJobs.filter((j) => j.status === 'failed' || j.status === 'cancelled').length;

  const handleClearFinished = async () => {
    if (clearing) return;
    setClearing(true);
    setError('');
    setNotice('');
    try {
      const res = await apiRequest<{ cleared: number; remaining_active: number }>('/api/jobs/clear', {
        method: 'POST',
      });
      setNotice(
        res.cleared > 0
          ? `Cleared ${res.cleared} finished ${res.cleared === 1 ? 'activity' : 'activities'}.`
          : 'No finished activities to clear.',
      );
      onRefresh();
    } catch (err: any) {
      setError(err?.message || 'Could not clear activity history');
    } finally {
      setClearing(false);
    }
  };

  const handleCancel = async (jobId: string) => {
    if (cancellingId) return;
    setCancellingId(jobId);
    setError('');
    try {
      await apiRequest(`/api/jobs/${jobId}/cancel`, { method: 'POST' });
      onRefresh();
    } catch (err: any) {
      setError(err?.message || 'Could not cancel job');
    } finally {
      setCancellingId(null);
    }
  };

  const handleDismiss = async (jobId: string) => {
    if (dismissingId) return;
    setDismissingId(jobId);
    setError('');
    try {
      await apiRequest(`/api/jobs/${jobId}`, { method: 'DELETE' });
      onRefresh();
    } catch (err: any) {
      setError(err?.message || 'Could not dismiss activity');
    } finally {
      setDismissingId(null);
    }
  };

  const renderSummaryChips = (j: JobRecord) => {
    const s = j.summary || {};
    if (Object.keys(s).length === 0) return null;
    return (
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, fontSize: 12 }}>
        {s.face_detections !== undefined && <span className="badge">Face detections: {s.face_detections}</span>}
        {s.groups_examined !== undefined && <span className="badge">Groups examined: {s.groups_examined}</span>}
        {Boolean(s.groups_split) && s.groups_split > 0 && (
          <span className="badge">Separated &amp; rechecked: {s.groups_split}</span>
        )}
        {s.groups_merged !== undefined && <span className="badge badge-green">Groups merged: {s.groups_merged}</span>}
        {Boolean(s.filename_assisted_merges) && s.filename_assisted_merges > 0 && (
          <span className="badge badge-green">Filename/sequence assisted: {s.filename_assisted_merges}</span>
        )}
        {Boolean(s.folder_assisted_merges) && s.folder_assisted_merges > 0 && (
          <span className="badge badge-green">Folder-assisted: {s.folder_assisted_merges}</span>
        )}
        {Boolean(s.videos_reassigned) && s.videos_reassigned > 0 && (
          <span className="badge badge-green">Videos reassigned: {s.videos_reassigned}</span>
        )}
        {s.videos_displayed !== undefined && <span className="badge">Videos displayed: {s.videos_displayed}</span>}
        {s.vision_calls !== undefined && <span className="badge">Vision calls: {s.vision_calls}</span>}
        {Array.isArray(s.models_used) && s.models_used.length > 0 && (
          <span className="badge badge-green">Models: {s.models_used.join(' → ')}</span>
        )}
        {s.added !== undefined && <span className="badge badge-green">Added: {s.added}</span>}
        {s.updated !== undefined && <span className="badge">Updated: {s.updated}</span>}
        {s.skipped_unchanged !== undefined && s.skipped_unchanged > 0 && <span className="badge">Unchanged: {s.skipped_unchanged}</span>}
        {s.sidecars_added !== undefined && s.sidecars_added > 0 && <span className="badge">Sidecars +{s.sidecars_added}</span>}
        {s.sidecars_updated !== undefined && s.sidecars_updated > 0 && <span className="badge">Sidecars updated: {s.sidecars_updated}</span>}
        {s.generated !== undefined && <span className="badge badge-green">Generated: {s.generated}</span>}
        {s.refreshed !== undefined && <span className="badge badge-green">Refreshed: {s.refreshed}</span>}
        {s.skipped_locked !== undefined && <span className="badge">Locked, kept: {s.skipped_locked}</span>}
        {s.excluded_short !== undefined && <span className="badge">&lt;120s excluded: {s.excluded_short}</span>}
        {s.unreadable !== undefined && s.unreadable > 0 && <span className="badge badge-warn">Unreadable: {s.unreadable}</span>}
        {s.sources_offline !== undefined && s.sources_offline > 0 && <span className="badge badge-warn">Offline sources: {s.sources_offline}</span>}
        {s.videos_scanned !== undefined && <span className="badge">Videos scanned: {s.videos_scanned}</span>}
        {s.videos_skipped !== undefined && s.videos_skipped > 0 && <span className="badge">Videos skipped: {s.videos_skipped}</span>}
        {s.analyzed !== undefined && <span className="badge badge-green">Analyzed: {s.analyzed}</span>}
        {s.ai_analyzed !== undefined && <span className="badge badge-green">AI analyzed: {s.ai_analyzed}</span>}
        {s.failed !== undefined && s.failed > 0 && s.ai_failed === undefined && <span className="badge badge-danger">Failed: {s.failed}</span>}
        {Array.isArray(s.failures) && s.failures.length > 0 && (
          <span className="badge badge-danger" data-testid="job-thumbnail-failures">
            Failed videos: {s.failures.slice(0, 6).map((item: { video_id?: number; error?: string }) => (
              item.video_id != null ? `#${item.video_id}${item.error ? ` ${item.error}` : ''}` : (item.error || 'unknown')
            )).join('; ')}
            {s.failures.length > 6 ? ` (+${s.failures.length - 6} more)` : ''}
          </span>
        )}
        {s.ai_failed !== undefined && s.ai_failed > 0 && <span className="badge badge-danger">AI failed: {s.ai_failed}</span>}
        {s.relinked !== undefined && s.relinked > 0 && <span className="badge badge-green">Relinked: {s.relinked}</span>}
        {Array.isArray(s.errors) && s.errors.length > 0 && (
          <span className="badge badge-danger">Analysis errors: {s.errors.length}</span>
        )}
        {Array.isArray(s.warnings) && s.warnings.length > 0 && (
          <span className="badge badge-warn">Scan warnings: {s.warnings.length}</span>
        )}
        {s.exact_groups !== undefined && s.exact_groups > 0 && <span className="badge">Exact dupes: {s.exact_groups}</span>}
        {s.reencode_groups !== undefined && s.reencode_groups > 0 && <span className="badge">Re-encode dupes: {s.reencode_groups}</span>}
        {s.confirmed_missing !== undefined && s.confirmed_missing > 0 && (
          <span className="badge badge-warn">Missing hidden: {s.confirmed_missing}</span>
        )}
        {Array.isArray(s.sheet_errors) && s.sheet_errors.length > 0 && (
          <span className="badge badge-warn">Sheet errors: {s.sheet_errors.length}</span>
        )}
        {Array.isArray(s.video_errors) && s.video_errors.length > 0 && (
          <span className="badge badge-danger">Video errors: {s.video_errors.length}</span>
        )}
        {s.vision_warning && <span className="badge badge-warn">{String(s.vision_warning)}</span>}
        {s.analysis_warning && <span className="badge badge-warn">{String(s.analysis_warning)}</span>}
        {s.pending_reviews != null && <span className="badge">Close matches at completion: {s.pending_reviews}</span>}
        {s.adapter_active != null && (
          <span className="badge">{s.adapter_active ? 'Learned matching' : 'Baseline matching'}{s.adapter_retrained ? ' · retrained' : ''}</span>
        )}
        {s.grouping_skipped && <span className="badge">Grouping skipped</span>}
        {s.grouping_mode && <span className="badge">Grouping: {String(s.grouping_mode)}</span>}
        {typeof s.grouping_elapsed_sec === 'number' && <span className="badge">Group {s.grouping_elapsed_sec}s</span>}
      </div>
    );
  };

  return (
    <div className="content-scroll">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 12, marginBottom: 14 }}>
        <div>
          <h1>Job Status &amp; Activity</h1>
          <p style={{ color: 'var(--text-secondary)', marginTop: 4 }}>
            Live progress, models invoked, and recent activity for the {profile === 'superuser' ? 'Super User' : 'Default'} profile.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button onClick={onRefresh}>
            <RefreshCw size={14} /> Refresh
          </button>
          <button
            className="btn-danger"
            onClick={handleClearFinished}
            disabled={clearing || allFinishedJobs.length === 0}
            data-testid="jobs-clear-btn"
          >
            <Trash2 size={14} /> Clear finished ({allFinishedJobs.length})
          </button>
        </div>
      </div>

      <div data-testid="face-scan-queue-controls" style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 14 }}>
        {(() => {
          const handleQueueAction = async (endpoint: string, fallbackNotice: string, resolveNotice?: (res: any) => string) => {
            if (queueBusy) return;
            setQueueBusy(true);
            setError('');
            setNotice('');
            try {
              const res = await apiRequest<any>(endpoint, { method: 'POST' });
              setQueueNotice(resolveNotice ? resolveNotice(res) : fallbackNotice);
              onRefresh();
            } catch (err: any) {
              setError(err?.message || 'Face Scan queue action failed');
            } finally {
              setQueueBusy(false);
            }
          };
          return (
            <>
              <button
                data-testid="face-scan-queue-pause"
                disabled={queueBusy}
                onClick={() => void handleQueueAction(
                  '/api/faces/scan-queue/pause',
                  'Face Scan queue pause requested.',
                  (res) => (res?.paused ? 'Face Scan queue paused.' : 'Face Scan queue pause requested.'),
                )}
              >
                Pause Face Scan queue
              </button>
              <button
                data-testid="face-scan-queue-resume"
                disabled={queueBusy}
                onClick={() => void handleQueueAction('/api/faces/scan-queue/resume', 'Face Scan queue resumed.')}
              >
                Resume Face Scan queue
              </button>
              <button
                data-testid="face-scan-queue-cancel"
                disabled={queueBusy}
                onClick={() => void handleQueueAction('/api/faces/scan-queue/cancel', 'Face Scan queue cancelled.')}
              >
                Cancel Face Scan queue
              </button>
            </>
          );
        })()}
        {queueNotice && <span data-testid="face-scan-queue-notice" className="badge">{queueNotice}</span>}
      </div>

      {/* Compact status counts */}
      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 14 }}>
        <span className="badge badge-green"><Activity size={12} /> Active: <AnimatedNumber value={activeJobs.length} /></span>
        <span className="badge"><CheckCircle2 size={12} /> Completed: <AnimatedNumber value={completedCount} /></span>
        <span className={failedCount > 0 ? 'badge badge-danger' : 'badge'}><XCircle size={12} /> Failed/Cancelled: <AnimatedNumber value={failedCount} /></span>
      </div>

      {notice && <div className="panel panel-notice">{notice}</div>}
      {error && <div className="panel panel-danger">{error}</div>}

      {/* Active Tasks pinned on top */}
      {activeJobs.length > 0 && (
        <div style={{ marginBottom: 18 }}>
          <h3 style={{ marginBottom: 8 }}>Active Tasks ({activeJobs.length})</h3>
          {activeJobs.map((j) => (
            <div key={j.id} className="panel" style={{ borderColor: 'var(--border-strong)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6, gap: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <strong>{friendlyJobTitle(j.job_type)}</strong>
                  <span className="badge badge-green">{j.status}</span>
                  <span style={{ fontSize: 12, color: 'var(--text-muted)', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                    <Clock size={12} /> {formatElapsed(j.started_at)}
                  </span>
                </div>
                <button
                  className="btn-danger"
                  disabled={cancellingId === j.id}
                  onClick={() => void handleCancel(j.id)}
                >
                  Cancel
                </button>
              </div>
              <div style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 6 }}>{j.stage}</div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 8 }}>
                <div className="progress-track" style={{ flex: 1 }}>
                  <ProgressFill value={Math.round(j.progress * 100)} />
                </div>
                <span style={{ fontSize: 12, fontWeight: 600, minWidth: 36, textAlign: 'right' }}>
                  <AnimatedNumber value={Math.round(j.progress * 100)} suffix="%" />
                </span>
              </div>
              {renderSummaryChips(j)}
            </div>
          ))}
        </div>
      )}

      {/* Recent Activity History */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
        <h3>Recent Activity ({filteredFinishedJobs.length})</h3>
        <SegmentedGlass>
          {(['all', 'completed', 'failed'] as const).map((mode) => (
            <button
              key={mode}
              className={filter === mode ? 'is-active' : ''}
              onClick={() => setFilter(mode)}
            >
              {mode === 'all' ? 'All' : mode === 'completed' ? 'Completed' : 'Failed / Cancelled'}
            </button>
          ))}
        </SegmentedGlass>
      </div>

      {filteredFinishedJobs.length === 0 ? (
        <div className="panel" style={{ color: 'var(--text-muted)' }}>
          {allFinishedJobs.length === 0 ? 'No finished activity recorded yet.' : 'No activities match this filter.'}
        </div>
      ) : (
        filteredFinishedJobs.map((j) => (
          <div key={j.id} className="panel">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6, gap: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <strong>{friendlyJobTitle(j.job_type)}</strong>
                <span className={`badge ${j.status === 'completed' ? 'badge-green' : j.status === 'failed' ? 'badge-danger' : 'badge-warn'}`}>
                  {j.status}
                </span>
                <span style={{ fontSize: 12, color: 'var(--text-muted)', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                  <Clock size={12} /> {formatTime(j.started_at)} · {formatElapsed(j.started_at, j.finished_at)}
                </span>
              </div>
              <button
                className="btn-quiet"
                title="Dismiss activity"
                aria-label="Dismiss activity"
                disabled={dismissingId === j.id}
                onClick={() => handleDismiss(j.id)}
                style={{ padding: 4 }}
              >
                <X size={14} />
              </button>
            </div>
            {j.stage && <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginBottom: 6 }}>{j.stage}</div>}
            {j.error && <div style={{ color: 'var(--danger-700)', fontSize: 12.5, marginBottom: 6 }}>{j.error}</div>}
            {renderSummaryChips(j)}
          </div>
        ))
      )}
    </div>
  );
};
