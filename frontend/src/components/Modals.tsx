import React, { useEffect, useState } from 'react';
import { AlertTriangle, BookmarkPlus, Eye, EyeOff, KeyRound, Lock, Shield, Trash2, X } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { CatalogueFilterState, LegacyInfo, ProfileId, ProfileState } from '../types';

export const ProfileSwitchModal: React.FC<{
  state: ProfileState;
  onClose: () => void;
  onSwitched: (next: ProfileState) => void;
}> = ({ state, onClose, onSwitched }) => {
  const isSetup = !state.superuser_initialized;
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirmPassword, setShowConfirmPassword] = useState(false);
  const [capsLockOn, setCapsLockOn] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        if (!busy) onClose();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [busy, onClose]);

  const checkCaps = (e: React.KeyboardEvent<HTMLInputElement>) => {
    setCapsLockOn(Boolean(e.getModifierState?.('CapsLock')));
  };

  const mismatch = isSetup && confirmPassword.length > 0 && password !== confirmPassword;
  const tooShort = password.length > 0 && password.length < 8;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    if (isSetup) {
      if (password.length < 8) {
        setError('Password must be at least 8 characters.');
        return;
      }
      if (password !== confirmPassword) {
        setError('Passwords do not match.');
        return;
      }
    }
    setBusy(true);
    try {
      let next: ProfileState;
      if (isSetup) {
        next = await apiRequest<ProfileState>('/api/profiles/superuser/setup', {
          method: 'POST',
          skipEpochHeaders: true,
          body: JSON.stringify({ password, confirm_password: confirmPassword }),
        });
      } else {
        next = await apiRequest<ProfileState>('/api/profiles/switch', {
          method: 'POST',
          skipEpochHeaders: true,
          body: JSON.stringify({ profile: 'superuser', password }),
        });
      }
      onSwitched(next);
      onClose();
    } catch (err: any) {
      setError(err?.message || 'Could not unlock Super User');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={() => { if (!busy) onClose(); }} data-testid="profile-switch-backdrop">
      <div className="modal-card" style={{ maxWidth: 420 }} onClick={(e) => e.stopPropagation()} data-testid="profile-switch-modal">
        <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: -8 }}>
          <button className="btn-quiet" onClick={onClose} aria-label="Close modal" disabled={busy}><X size={16} /></button>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', textAlign: 'center', marginBottom: 18 }}>
          <span className="auth-modal-emblem" style={{ marginBottom: 12 }} aria-hidden="true">
            <Shield size={22} />
          </span>
          <h2 style={{ marginBottom: 6 }}>
            {isSetup ? 'Set Up Super User' : 'Unlock Super User'}
          </h2>
          <p style={{ color: 'var(--text-secondary)', margin: 0, fontSize: 13, maxWidth: 340, lineHeight: 1.45 }}>
            {isSetup
              ? 'Encrypts its SQLCipher database and all private previews using Argon2id key derivation.'
              : 'Enter your password to decrypt and open your Super User vault.'}
          </p>
        </div>
        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <label>
            <div style={{ fontSize: 12, fontWeight: 550, color: 'var(--text-secondary)', marginBottom: 5 }}>
              {isSetup ? 'New password (min 8 characters)' : 'Password'}
            </div>
            <div className="password-field-wrap">
              <input
                type={showPassword ? 'text' : 'password'}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                onKeyUp={checkCaps}
                onKeyDown={checkCaps}
                required
                minLength={isSetup ? 8 : 1}
                autoFocus
                placeholder={isSetup ? 'At least 8 characters' : 'Enter password'}
                data-testid="superuser-password-input"
              />
              <button
                type="button"
                className="password-eye-btn"
                onClick={() => setShowPassword((v) => !v)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
                data-testid="superuser-password-toggle"
              >
                {showPassword ? <EyeOff size={15} /> : <Eye size={15} />}
              </button>
            </div>
          </label>
          {isSetup && (
            <label>
              <div style={{ fontSize: 12, fontWeight: 550, color: 'var(--text-secondary)', marginBottom: 5 }}>
                Confirm password
              </div>
              <div className="password-field-wrap">
                <input
                  type={showConfirmPassword ? 'text' : 'password'}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  onKeyUp={checkCaps}
                  onKeyDown={checkCaps}
                  required
                  minLength={8}
                  placeholder="Re-enter password"
                  data-testid="superuser-confirm-input"
                />
                <button
                  type="button"
                  className="password-eye-btn"
                  onClick={() => setShowConfirmPassword((v) => !v)}
                  aria-label={showConfirmPassword ? 'Hide confirm password' : 'Show confirm password'}
                >
                  {showConfirmPassword ? <EyeOff size={15} /> : <Eye size={15} />}
                </button>
              </div>
            </label>
          )}
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center' }}>
            {capsLockOn && (
              <span className="caps-lock-pill" data-testid="caps-lock-warning">
                Caps Lock is on
              </span>
            )}
            {isSetup && tooShort && (
              <span className="badge badge-warn">Minimum 8 characters</span>
            )}
            {mismatch && (
              <span className="badge badge-danger" data-testid="password-mismatch-warning">Passwords do not match</span>
            )}
          </div>
          {error && <div className="badge badge-danger" style={{ padding: '7px 12px', borderRadius: 10, justifyContent: 'center' }}>{error}</div>}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 6 }}>
            <button
              type="submit"
              className="btn-primary"
              disabled={busy || !password || mismatch || (isSetup && password.length < 8)}
              style={{ width: '100%', padding: '10px 14px', borderRadius: '999px' }}
              data-testid="superuser-submit-btn"
            >
              {isSetup ? <KeyRound size={14} /> : <Lock size={14} />}
              {busy ? 'Unlocking…' : isSetup ? 'Create & Open Super User' : 'Unlock Super User'}
            </button>
            <button type="button" className="btn-quiet" onClick={onClose} disabled={busy} style={{ width: '100%', borderRadius: '999px' }}>
              Cancel
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};

export const LegacyMigrationModal: React.FC<{
  legacy: LegacyInfo;
  onDismiss: () => void;
  onMigrated: () => void;
}> = ({ legacy, onDismiss, onMigrated }) => {
  const [dest, setDest] = useState<ProfileId>('default');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        if (!busy) onDismiss();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [busy, onDismiss]);

  const handleMigrate = async () => {
    setBusy(true);
    setError('');
    try {
      await apiRequest('/api/legacy/migrate', {
        method: 'POST',
        skipEpochHeaders: true,
        body: JSON.stringify({ destination_profile: dest, password: password || undefined }),
      });
      onMigrated();
    } catch (err: any) {
      setError(err?.message || 'Migration failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={() => { if (!busy) onDismiss(); }}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
          <h2>Older single-library installation found</h2>
          <button className="btn-quiet" onClick={onDismiss} disabled={busy} aria-label="Close"><X size={16} /></button>
        </div>
        <p style={{ color: 'var(--text-secondary)', marginTop: 0 }}>{legacy.message}</p>
        <div className="panel" style={{ fontSize: 13 }}>
          <div><strong>Database:</strong> {legacy.legacy_path}</div>
          <div><strong>Videos:</strong> {legacy.video_count ?? 0} &nbsp;|&nbsp; <strong>Actresses:</strong> {legacy.actress_count ?? 0}</div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginBottom: 12 }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <input type="radio" checked={dest === 'default'} onChange={() => setDest('default')} />
            Move contents into <strong>Default</strong> profile (passwordless)
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <input type="radio" checked={dest === 'superuser'} onChange={() => setDest('superuser')} />
            Move & encrypt contents into <strong>Super User</strong> profile
          </label>
          {dest === 'superuser' && (
            <div className="password-field-wrap">
              <input
                type={showPassword ? 'text' : 'password'}
                placeholder="Super User password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
              <button
                type="button"
                className="password-eye-btn"
                onClick={() => setShowPassword((v) => !v)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
              >
                {showPassword ? <EyeOff size={15} /> : <Eye size={15} />}
              </button>
            </div>
          )}
        </div>
        {error && <div className="badge badge-danger" style={{ padding: '6px 10px', marginBottom: 8 }}>{error}</div>}
        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
          <button onClick={onDismiss} disabled={busy}>Decide later</button>
          <button className="btn-primary" disabled={busy} onClick={handleMigrate}>
            {busy ? 'Migrating…' : `Migrate to ${dest === 'superuser' ? 'Super User' : 'Default'}`}
          </button>
        </div>
      </div>
    </div>
  );
};

export interface DeleteTarget {
  kind: 'video' | 'folder';
  videoId?: number;
  videoIds?: number[];
  sourceId?: number;
  title: string;
  pcPath: string;
}

export const DeleteConfirmModal: React.FC<{
  target: DeleteTarget;
  onClose: () => void;
  onDeleted: () => void;
}> = ({ target, onClose, onDeleted }) => {
  const [deleteFiles, setDeleteFiles] = useState(false);
  const [permanent, setPermanent] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const needsCheck = deleteFiles && (target.kind === 'folder' || permanent);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        if (!busy) onClose();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [busy, onClose]);

  const handleConfirm = async () => {
    setBusy(true);
    setError('');
    let deletedCount = 0;
    try {
      if (target.kind === 'video') {
        const ids = (target.videoIds && target.videoIds.length > 0)
          ? target.videoIds
          : (target.videoId != null ? [target.videoId] : []);
        for (const videoId of ids) {
          await apiRequest('/api/files/delete-video', {
            method: 'POST',
            body: JSON.stringify({
              video_id: videoId,
              delete_original_file: deleteFiles,
              permanent,
              confirmed: confirmed || !needsCheck,
            }),
          });
          deletedCount += 1;
        }
      } else {
        await apiRequest('/api/files/delete-folder', {
          method: 'POST',
          body: JSON.stringify({
            source_id: target.sourceId,
            folder_path: target.pcPath,
            delete_original_files: deleteFiles,
            permanent,
            confirmed,
          }),
        });
        deletedCount += 1;
      }
      onDeleted();
      onClose();
    } catch (err: any) {
      if (deletedCount > 0) onDeleted();
      setError(
        deletedCount > 0
          ? `Deleted ${deletedCount} item(s) before an error occurred: ${err?.message || 'Delete failed'}`
          : (err?.message || 'Delete failed'),
      );
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={() => { if (!busy) onClose(); }}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
          <h2 style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--danger-700)' }}>
            <AlertTriangle size={20} /> {target.kind === 'video' ? ((target.videoIds && target.videoIds.length > 1) ? `Delete ${target.videoIds.length} videos` : 'Delete video') : 'Delete folder'}
          </h2>
          <button className="btn-quiet" onClick={onClose} disabled={busy}><X size={16} /></button>
        </div>

        <div className="panel" style={{ fontSize: 12.5, wordBreak: 'break-all' }}>
          <div style={{ fontWeight: 600, marginBottom: 4 }}>{target.title}</div>
          <div style={{ color: 'var(--text-muted)' }}>PC path: {target.pcPath}</div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginBottom: 14 }}>
          <label style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
            <input type="radio" checked={!deleteFiles} onChange={() => { setDeleteFiles(false); setPermanent(false); }} />
            <span>
              <strong>Remove from catalogue only</strong>
              <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>Original files remain untouched on your PC.</div>
            </span>
          </label>
          <label style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
            <input type="radio" checked={deleteFiles} onChange={() => setDeleteFiles(true)} />
            <span>
              <strong>Delete original {target.kind === 'video' ? 'file' : 'folder and files'} from PC</strong>
              <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                Uses Windows Recycle Bin when supported so files remain recoverable.
              </div>
            </span>
          </label>

          {deleteFiles && (
            <label style={{ display: 'flex', gap: 9, alignItems: 'center', marginLeft: 24, cursor: 'pointer' }}>
              <input type="checkbox" className="checkbox-native" checked={permanent} onChange={(e) => setPermanent(e.target.checked)} />
              <span>Permanent Delete (bypass Recycle Bin if unsupported or desired)</span>
            </label>
          )}

          {needsCheck && (
            <label className="panel-danger" style={{ display: 'flex', gap: 9, alignItems: 'center', borderRadius: 12, border: '1px solid var(--danger-border)', cursor: 'pointer' }}>
              <input type="checkbox" className="checkbox-native" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
              <span style={{ color: 'var(--danger-700)', fontWeight: 500 }}>
                I confirm Delete for this {target.kind === 'folder' ? 'entire PC folder' : 'file permanently'}.
              </span>
            </label>
          )}
        </div>

        {error && <div className="badge badge-danger" style={{ padding: '6px 10px', marginBottom: 10 }}>{error}</div>}

        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
          <button onClick={onClose} disabled={busy}>Cancel</button>
          <button
            className="btn-danger"
            disabled={busy || (needsCheck && !confirmed)}
            onClick={handleConfirm}
          >
            <Trash2 size={14} /> {busy ? 'Deleting…' : target.kind === 'video' ? 'Delete video' : 'Delete folder'}
          </button>
        </div>
      </div>
    </div>
  );
};

export const SaveCollectionModal: React.FC<{
  filters: CatalogueFilterState;
  folderName?: string;
  actressName?: string;
  onClose: () => void;
  onSaved: (name: string) => void;
}> = ({ filters, folderName, actressName, onClose, onSaved }) => {
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        if (!busy) onClose();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [busy, onClose]);

  const activeSummary: string[] = [];
  if (filters.q.trim()) activeSummary.push(`Search: "${filters.q.trim()}"`);
  if (filters.source_id !== null) activeSummary.push(`Folder: ${folderName || `#${filters.source_id}`}`);
  if (filters.keyword) activeSummary.push(`Keyword: ${filters.keyword}`);
  if (filters.ext) activeSummary.push(`Format: ${filters.ext.toUpperCase()}`);
  if (filters.resolution) activeSummary.push(`Resolution: ${filters.resolution.toUpperCase()}`);
  if (filters.uncredited) activeSummary.push('Uncredited only');
  else if (filters.actress_id !== null) activeSummary.push(`Actress: ${actressName || `#${filters.actress_id}`}`);
  if (filters.watched) activeSummary.push(filters.watched);
  if (filters.rating) activeSummary.push(`Rating: ${filters.rating}`);
  if (filters.continue_watching) activeSummary.push('Continue Watching');
  if (filters.group_by_actress) activeSummary.push('Grouped by actress');
  if (filters.duration_min || filters.duration_max) {
    activeSummary.push(`Duration: ${filters.duration_min || '0'}s–${filters.duration_max || '∞'}s`);
  }
  activeSummary.push(`Sort: ${filters.sort_by} (${filters.sort_dir})`);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = name.trim();
    if (!cleaned) return;
    setBusy(true);
    setError('');
    try {
      await apiRequest('/api/collections', {
        method: 'POST',
        body: JSON.stringify({ name: cleaned, filters }),
      });
      onSaved(cleaned);
      onClose();
    } catch (err: any) {
      setError(err?.message || 'Could not save collection');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={() => { if (!busy) onClose(); }}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()} data-testid="save-collection-modal">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
          <h2 style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <BookmarkPlus size={20} /> Save Collection
          </h2>
          <button className="btn-quiet" onClick={onClose} disabled={busy}><X size={16} /></button>
        </div>
        <p style={{ color: 'var(--text-secondary)', marginTop: 0 }}>
          Save the current search, filters, and sort order under the active profile for one-click access.
        </p>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 14 }}>
          {activeSummary.map((s) => (
            <span key={s} className="badge badge-accent">{s}</span>
          ))}
        </div>
        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <label>
            <div style={{ fontSize: 12, marginBottom: 4 }}>Collection name</div>
            <input
              type="text"
              placeholder="e.g. Unwatched 4K Favorites"
              value={name}
              onChange={(e) => setName(e.target.value)}
              required
              autoFocus
              data-testid="collection-name-input"
              style={{ width: '100%' }}
            />
          </label>
          {error && <div className="badge badge-danger" style={{ padding: '6px 10px' }}>{error}</div>}
          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 6 }}>
            <button type="button" onClick={onClose} disabled={busy}>Cancel</button>
            <button type="submit" className="btn-primary" disabled={busy || !name.trim()} data-testid="save-collection-submit">
              {busy ? 'Saving…' : 'Save collection'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
