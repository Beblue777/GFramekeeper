import React, { useEffect, useRef, useState } from 'react';
import { FolderPlus, HardDrive, RefreshCw, RotateCcw, Trash2, WifiOff } from 'lucide-react';
import { apiRequest, pickFolderNative } from '../api/client';
import type { ProfileId, SourceFolder } from '../types';
import type { DeleteTarget } from './Modals';
import { LibraryPipelineGuide } from './LibraryPipelineGuide';
import { AnimatedNumber } from './AnimatedNumber';

interface FoldersViewProps {
  profile: ProfileId;
  epoch: number;
  refreshToken?: number;
  sources: SourceFolder[];
  onSourcesChanged: () => void;
  onRequestDelete: (target: DeleteTarget) => void;
}

export const FoldersView: React.FC<FoldersViewProps> = ({
  profile, epoch, refreshToken = 0, sources, onSourcesChanged, onRequestDelete,
}) => {
  const [newPath, setNewPath] = useState('');
  const [reconnectDrafts, setReconnectDrafts] = useState<Record<number, string>>({});
  const [reconnectOpenId, setReconnectOpenId] = useState<number | null>(null);
  const [unreadable, setUnreadable] = useState<any[]>([]);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const unreadableSeqRef = useRef(0);

  const loadUnreadable = async (signal?: AbortSignal) => {
    const seq = ++unreadableSeqRef.current;
    try {
      const res = await apiRequest<{ items: any[] }>('/api/videos/unreadable', { signal });
      if (seq !== unreadableSeqRef.current || signal?.aborted) return;
      setUnreadable(res.items || []);
    } catch {
      // Non-fatal unreadable list refresh
    }
  };

  useEffect(() => {
    const ac = new AbortController();
    void loadUnreadable(ac.signal);
    return () => ac.abort();
  }, [profile, epoch, sources]);

  const handleAddSource = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newPath.trim() || busy) return;
    setBusy(true);
    setError('');
    try {
      await apiRequest('/api/sources', { method: 'POST', body: JSON.stringify({ path: newPath.trim() }) });
      setNewPath('');
      onSourcesChanged();
      setNotice('Source folder added. Use Scan for new or changed videos to ingest it.');
    } catch (err: any) {
      setError(err?.message || 'Could not add folder');
    } finally {
      setBusy(false);
    }
  };

  const handleBrowse = async () => {
    const picked = await pickFolderNative();
    if (picked) setNewPath(picked);
  };

  const handleScan = async (mode: 'incremental' | 'full', sourceId?: number) => {
    if (busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await apiRequest(`/api/scan/${mode}`, {
        method: 'POST',
        body: JSON.stringify({ source_id: sourceId ?? null, blocking: false }),
      });
      setNotice(mode === 'incremental' ? 'Started: Scan for new or changed videos.' : 'Started: Full Scan and Analyze.');
    } catch (err: any) {
      setError(err?.message || 'Could not start scan');
    } finally {
      setBusy(false);
    }
  };

  const handleReconnect = async (s: SourceFolder, overridePath?: string) => {
    if (busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const targetPath = (overridePath ?? '').trim();
      await apiRequest(`/api/sources/${s.id}/reconnect`, {
        method: 'POST',
        body: JSON.stringify(targetPath ? { new_path: targetPath } : {}),
      });
      setReconnectOpenId(null);
      setReconnectDrafts((prev) => {
        const next = { ...prev };
        delete next[s.id];
        return next;
      });
      onSourcesChanged();
      setNotice(`Reconnected ${s.name}.`);
    } catch (err: any) {
      setError(err?.message || 'Source is still offline');
    } finally {
      setBusy(false);
    }
  };

  const handleBrowseReconnect = async (sourceId: number) => {
    const picked = await pickFolderNative();
    if (picked) {
      setReconnectDrafts((prev) => ({ ...prev, [sourceId]: picked }));
    }
  };

  const handleRetryUnreadable = async () => {
    if (busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const res = await apiRequest<any>('/api/videos/unreadable/retry', { method: 'POST', body: JSON.stringify({}) });
      setNotice(`Retried ${res.retried} unreadable files: ${res.recovered} recovered, ${res.excluded_short} <120s, ${res.still_unreadable} still unreadable.`);
      await loadUnreadable();
      onSourcesChanged();
    } catch (err: any) {
      setError(err?.message || 'Retry failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="content-scroll">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: 14, flexWrap: 'wrap', gap: 10 }}>
        <div>
          <h1>Folders & Scanning</h1>
          <div style={{ color: 'var(--text-secondary)', fontSize: 13 }}>
            Videos under 120 seconds are excluded from ingestion and counts; 120 seconds qualifies.
            Folder Scan does not detect faces. After videos appear, run Face Scan on Actresses.
          </div>
        </div>
      </div>

      {notice && <div className="panel panel-notice">{notice}</div>}
      {error && <div className="panel panel-danger">{error}</div>}

      <div className="panel">
        <h3 style={{ marginBottom: 8 }}>Add local source folder</h3>
        <form onSubmit={handleAddSource} style={{ display: 'flex', gap: 8 }}>
          <input
            type="text"
            placeholder="e.g. D:\Videos\Collection"
            value={newPath}
            onChange={(e) => setNewPath(e.target.value)}
            style={{ flex: 1 }}
          />
          <button type="button" onClick={handleBrowse}>Browse</button>
          <button type="submit" className="btn-primary" disabled={busy}><FolderPlus size={14} /> Add folder</button>
        </form>
      </div>

      <div className="folder-scan-cards">
        <div className="panel folder-scan-card">
          <h3>Everyday update</h3>
          <p>Use this after adding, renaming, or replacing files. It ingests new or changed videos only. It does not retag old files, detect faces, or regroup actresses.</p>
          <button className="btn-primary" disabled={busy} onClick={() => handleScan('incremental')}>
            <RefreshCw size={14} /> Scan for new or changed videos
          </button>
        </div>
        <div className="panel folder-scan-card">
          <h3>Full Scan and Analyze</h3>
          <p>Use this to rebuild every video, refresh unlocked previews, recheck duplicates, and re-run visual tagging. It still does not run Face Scan. After this, scan faces if actress groups need updating.</p>
          <button disabled={busy} onClick={() => handleScan('full')}>
            <RotateCcw size={14} /> Full Scan and Analyze
          </button>
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {sources.length === 0 && (
          <div className="panel" style={{ color: 'var(--text-muted)' }}>
            No source folders added yet. Add a local folder above, then run <strong>Scan for new or changed videos</strong>. After videos appear, open Actresses and run Face Scan.
          </div>
        )}
        {sources.map((s) => (
          <div key={s.id} className="panel" style={{ marginBottom: 0, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                {s.status === 'offline' ? <WifiOff size={16} color="var(--warn-700)" /> : <HardDrive size={16} color="var(--system-green)" />}
                <strong>{s.name}</strong>
                <span className={`badge ${s.status === 'offline' ? 'badge-warn' : 'badge-green'}`}>
                  {s.status === 'offline' ? 'Offline' : 'Online'}
                </span>
                <span className="badge"><AnimatedNumber value={s.video_count} /> videos</span>
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 2 }}>{s.path}</div>
              {s.last_error && <div style={{ fontSize: 12, color: 'var(--warn-700)', marginTop: 2 }}>{s.last_error}</div>}
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {s.status === 'offline' && (
                <>
                  <button className="btn-primary" disabled={busy} onClick={() => handleReconnect(s)}>Reconnect</button>
                  <button disabled={busy} onClick={() => {
                    setReconnectOpenId((cur) => (cur === s.id ? null : s.id));
                    setReconnectDrafts((prev) => (prev[s.id] !== undefined ? prev : { ...prev, [s.id]: s.path }));
                  }}>Change path</button>
                </>
              )}
              <button disabled={busy} onClick={() => handleScan('incremental', s.id)}>Scan new/changed</button>
              <button disabled={busy} onClick={() => handleScan('full', s.id)} title="Rebuild this folder and re-analyze tags. Does not run Face Scan.">Full Scan and Analyze</button>
              <button
                disabled={busy}
                data-testid={`refresh-folder-thumbnails-${s.id}`}
                title="Regenerate face thumbnails in this folder. Locked thumbnails stay in place."
                onClick={async () => {
                  if (busy) return;
                  setBusy(true);
                  setError('');
                  setNotice('');
                  try {
                    await apiRequest('/api/thumbnails/refresh', {
                      method: 'POST',
                      body: JSON.stringify({ source_id: s.id, blocking: false }),
                    });
                    setNotice(`Refreshing thumbnails in ${s.name}. Locked thumbnails stay in place. Job Status shows refreshed, locked, and failed.`);
                  } catch (err: any) {
                    setError(err?.message || 'Could not refresh thumbnails');
                  } finally {
                    setBusy(false);
                  }
                }}
              >
                <RefreshCw size={13} /> Refresh thumbnails
              </button>
              <button
                className="btn-danger"
                onClick={() => onRequestDelete({ kind: 'folder', sourceId: s.id, title: s.name, pcPath: s.path })}
              >
                <Trash2 size={13} /> Delete folder
              </button>
            </div>
            {s.status === 'offline' && reconnectOpenId === s.id && (
              <div style={{ width: '100%', display: 'flex', gap: 8, marginTop: 6 }}>
                <input
                  type="text"
                  value={reconnectDrafts[s.id] ?? s.path}
                  onChange={(e) => setReconnectDrafts((prev) => ({ ...prev, [s.id]: e.target.value }))}
                  placeholder="New path for moved/re-lettered drive"
                  style={{ flex: 1 }}
                />
                <button type="button" onClick={() => handleBrowseReconnect(s.id)}>Browse</button>
                <button type="button" className="btn-primary" disabled={busy} onClick={() => handleReconnect(s, reconnectDrafts[s.id])}>
                  Apply &amp; Reconnect
                </button>
              </div>
            )}
          </div>
        ))}
      </div>

      <LibraryPipelineGuide profile={profile} epoch={epoch} refreshToken={refreshToken} />

      {unreadable.length > 0 && (
        <div className="panel" style={{ marginTop: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <h3>Unreadable / Unknown Duration ({unreadable.length})</h3>
            <button disabled={busy} onClick={handleRetryUnreadable}>Retry probe</button>
          </div>
          {unreadable.map((u) => (
            <div key={u.id} style={{ fontSize: 12, color: 'var(--text-secondary)', padding: '4px 0', borderBottom: '1px solid var(--border-subtle)' }}>
              <strong>{u.filename}</strong> — {u.probe_error || 'Duration unreadable'}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
