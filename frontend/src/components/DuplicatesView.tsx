import React, { useEffect, useRef, useState } from 'react';
import { Copy, FolderOpen, RefreshCw, Trash2 } from 'lucide-react';
import { apiRequest, assetUrl, formatBytes, formatDuration, showInExplorerNative } from '../api/client';
import type { DuplicateGroup, ProfileId } from '../types';
import type { DeleteTarget } from './Modals';

interface DuplicatesViewProps {
  profile: ProfileId;
  epoch: number;
  refreshToken: number;
  onOpenVideo: (videoId: number) => void;
  onRequestDelete: (target: DeleteTarget) => void;
}

export const DuplicatesView: React.FC<DuplicatesViewProps> = ({
  profile, epoch, refreshToken, onOpenVideo, onRequestDelete,
}) => {
  const [groups, setGroups] = useState<DuplicateGroup[]>([]);
  const [counts, setCounts] = useState({ exact: 0, reencode: 0 });
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const loadSeqRef = useRef(0);

  const load = async (signal?: AbortSignal) => {
    const seq = ++loadSeqRef.current;
    try {
      const res = await apiRequest<{ groups: DuplicateGroup[]; exact_count: number; reencode_count: number }>('/api/duplicates', { signal });
      if (seq !== loadSeqRef.current || signal?.aborted) return;
      setError('');
      setGroups(res.groups || []);
      setCounts({ exact: res.exact_count || 0, reencode: res.reencode_count || 0 });
    } catch (err: any) {
      if (seq !== loadSeqRef.current || signal?.aborted || err?.name === 'AbortError') return;
      setError(err?.message || 'Could not load duplicate groups');
    }
  };

  useEffect(() => {
    const ac = new AbortController();
    void load(ac.signal);
    return () => ac.abort();
  }, [profile, epoch, refreshToken]);

  const handleScanDuplicates = async () => {
    if (busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await apiRequest('/api/duplicates/index', { method: 'POST', body: JSON.stringify({ blocking: false }) });
      setNotice('Duplicate indexing job started in background.');
    } catch (err: any) {
      setError(err?.message || 'Could not start duplicate indexing');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="content-scroll">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: 14, flexWrap: 'wrap', gap: 10 }}>
        <div>
          <h1>Duplicates</h1>
          <div style={{ color: 'var(--text-secondary)', fontSize: 13 }}>
            {counts.exact} exact copy groups (listed first) · {counts.reencode} likely re-encode groups
          </div>
        </div>
        <button className="btn-primary" disabled={busy} onClick={handleScanDuplicates}>
          <RefreshCw size={14} /> Index duplicates
        </button>
      </div>

      {notice && <div className="panel panel-notice">{notice}</div>}
      {error && <div className="panel panel-danger">{error}</div>}

      {groups.length === 0 && (
        <div className="panel" style={{ color: 'var(--text-muted)' }}>
          No duplicate groups detected yet. Run <strong>Index duplicates</strong> to hash size collisions and compare perceptual frame signatures.
        </div>
      )}

      {groups.map((g) => (
        <div key={g.group_id} className="panel">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Copy size={16} />
              <span className={`badge ${g.kind === 'exact' ? 'badge-green' : 'badge-warn'}`}>{g.label}</span>
              <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>{g.suggestion.reason}</span>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {g.items.map((v) => {
              const isSuggested = g.suggestion.suggested_video_id === v.id;
              return (
                <div
                  key={v.id}
                  className={isSuggested ? 'glass-well-accent' : 'glass-well'}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: '120px 1fr auto',
                    gap: 12,
                    alignItems: 'center',
                  }}
                >
                  <div
                    onClick={() => onOpenVideo(v.id)}
                    className="glass-media-well"
                    style={{ width: 120, height: 68, borderRadius: 10, cursor: 'pointer' }}
                  >
                    {v.thumbnail_rel && (
                      <img src={assetUrl(profile, v.thumbnail_rel, v.updated_at)} loading="lazy" decoding="async" alt={v.title} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                    )}
                  </div>

                  <div style={{ minWidth: 0 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      <strong style={{ cursor: 'pointer' }} onClick={() => onOpenVideo(v.id)}>{v.title}</strong>
                      {isSuggested && <span className="badge badge-green">Suggested better version</span>}
                      {g.suggestion.is_tie && <span className="badge">Tie</span>}
                    </div>
                    <div style={{ fontSize: 12, color: 'var(--text-muted)', wordBreak: 'break-all', marginTop: 2 }}>
                      {v.path}
                    </div>
                    <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 4 }}>
                      {v.width && v.height ? `${v.width}×${v.height}` : '—'} ·{' '}
                      {v.fps ? `${v.fps} fps` : '—'} ·{' '}
                      {v.bitrate ? `${(v.bitrate / 1_000_000).toFixed(2)} Mbps` : '—'} ·{' '}
                      {formatDuration(v.duration)} · {formatBytes(v.size_bytes)} · {v.ext.toUpperCase()}
                    </div>
                  </div>

                  <div style={{ display: 'flex', gap: 6, flexDirection: 'column' }}>
                    <button onClick={() => {
                      setError('');
                      showInExplorerNative(v.path).catch((err: any) => setError(err?.message || 'Could not open Windows Explorer'));
                    }}>
                      <FolderOpen size={13} /> Show in Windows Explorer
                    </button>
                    <button
                      className="btn-danger"
                      onClick={() => onRequestDelete({ kind: 'video', videoId: v.id, title: v.title, pcPath: v.path })}
                    >
                      <Trash2 size={13} /> Delete video
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );
};
