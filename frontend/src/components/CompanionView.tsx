import React, { useEffect, useRef, useState } from 'react';
import { Eye, EyeOff, Minimize2, QrCode, ShieldCheck, ShieldOff, Smartphone, Trash2, Wifi, WifiOff } from 'lucide-react';
import { apiRequest, hideToTrayNative, isTauriEnv, setMinimizeToTrayNative } from '../api/client';
import { AnimatedNumber } from './AnimatedNumber';
import { CopyButton } from './CopyButton';

export const CompanionView: React.FC = () => {
  const [remote, setRemote] = useState<any>(null);
  const [devices, setDevices] = useState<any[]>([]);
  const [pairing, setPairing] = useState<any | null>(null);
  const [pairingRemainingSec, setPairingRemainingSec] = useState<number>(0);
  const [firewall, setFirewall] = useState<any>(null);
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [port, setPort] = useState(8443);
  const [bindHost, setBindHost] = useState('0.0.0.0');
  const [bonjourName, setBonjourName] = useState('vHotpot PC');
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [pairingBusy, setPairingBusy] = useState(false);
  const timersRef = useRef<number[]>([]);
  const settingsSeqRef = useRef(0);
  const [settingsBusy, setSettingsBusy] = useState(false);

  useEffect(() => {
    return () => {
      for (const id of timersRef.current) window.clearTimeout(id);
      timersRef.current = [];
    };
  }, []);

  const load = async (isCancelled?: () => boolean) => {
    const res = await apiRequest<any>('/api/companion/settings', { skipEpochHeaders: true });
    if (isCancelled?.()) return;
    setRemote(res.remote);
    setDevices(res.devices || []);
    setUsername(res.remote.username || '');
    setPort(res.remote.port || 8443);
    setBindHost(res.remote.bind_host || '0.0.0.0');
    setBonjourName(res.remote.bonjour_name || 'vHotpot PC');
    try {
      const fw = await apiRequest<any>('/api/companion/firewall', { skipEpochHeaders: true });
      if (!isCancelled?.()) setFirewall(fw);
    } catch {
      if (!isCancelled?.()) setFirewall(null);
    }
  };

  useEffect(() => {
    let cancelled = false;
    load(() => cancelled).catch((e) => {
      if (!cancelled) setError(e?.message || 'Could not load companion settings');
    });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!pairing?.expires_at) {
      setPairingRemainingSec(0);
      return;
    }
    const tick = () => {
      const left = Math.max(0, Math.floor(pairing.expires_at - Date.now() / 1000));
      setPairingRemainingSec(left);
    };
    tick();
    const id = window.setInterval(tick, 1000);
    return () => window.clearInterval(id);
  }, [pairing?.expires_at]);

  const handleAllowFirewall = async () => {
    setError('');
    setNotice('');
    try {
      const res = await apiRequest<any>('/api/companion/firewall/allow', {
        method: 'POST',
        skipEpochHeaders: true,
      });
      if (res.requested) {
        setNotice('Windows Firewall prompt opened. Approve UAC, then click Refresh status after a second.');
        const tid = window.setTimeout(() => {
          apiRequest<any>('/api/companion/firewall', { skipEpochHeaders: true })
            .then(setFirewall)
            .catch(() => {});
        }, 2500);
        timersRef.current.push(tid);
      } else {
        setError('Windows Firewall elevation was cancelled or unavailable.');
      }
    } catch (err: any) {
      setError(err?.message || 'Could not update Windows Firewall rule');
    }
  };

  const updateSettings = async (patch: Record<string, any>) => {
    const seq = ++settingsSeqRef.current;
    setSettingsBusy(true);
    setError('');
    setNotice('');
    try {
      const res = await apiRequest<any>('/api/companion/settings', {
        method: 'PUT',
        skipEpochHeaders: true,
        body: JSON.stringify(patch),
      });
      if (seq !== settingsSeqRef.current) return;
      setRemote(res.remote);
      setDevices(res.devices || []);
      if (typeof patch.minimize_to_tray === 'boolean') {
        await setMinimizeToTrayNative(patch.minimize_to_tray);
      }
      if ('port' in patch || 'allow_insecure_http_stream' in patch) {
        try {
          const fw = await apiRequest<any>('/api/companion/firewall', { skipEpochHeaders: true });
          setFirewall(fw);
        } catch {
          // ignore
        }
      }
      setNotice('Companion LAN settings saved.');
    } catch (err: any) {
      if (seq !== settingsSeqRef.current) return;
      setError(err?.message || 'Failed to update settings');
    } finally {
      if (seq === settingsSeqRef.current) setSettingsBusy(false);
    }
  };

  const handleSaveCreds = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setNotice('');
    try {
      const res = await apiRequest<any>('/api/companion/credentials', {
        method: 'POST',
        skipEpochHeaders: true,
        body: JSON.stringify({ username, password }),
      });
      setRemote(res.remote);
      setPassword('');
      setNotice('Companion username & password saved.');
    } catch (err: any) {
      setError(err?.message || 'Could not save credentials');
    }
  };

  const handleStartPairing = async () => {
    if (pairingBusy) return;
    setPairingBusy(true);
    setError('');
    try {
      const res = await apiRequest<any>('/api/companion/pair/start', {
        method: 'POST',
        skipEpochHeaders: true,
      });
      setPairing(res.pairing);
      // Refresh remote/devices without clobbering unsaved draft form fields
      const st = await apiRequest<any>('/api/companion/settings', { skipEpochHeaders: true });
      setRemote(st.remote);
      setDevices(st.devices || []);
    } catch (err: any) {
      setError(err?.message || 'Could not start pairing');
    } finally {
      setPairingBusy(false);
    }
  };

  const handleRevoke = async (deviceId: string) => {
    setError('');
    setNotice('');
    try {
      const res = await apiRequest<any>(`/api/companion/devices/${deviceId}/revoke`, {
        method: 'POST',
        skipEpochHeaders: true,
      });
      setDevices(res.devices || []);
      setNotice('Device revoked immediately. Other paired devices remain usable.');
    } catch (err: any) {
      setError(err?.message || 'Could not revoke device');
    }
  };

  const handleForget = async (deviceId: string) => {
    setError('');
    setNotice('');
    try {
      const res = await apiRequest<any>(`/api/companion/devices/${deviceId}/forget`, {
        method: 'POST',
        skipEpochHeaders: true,
      });
      setDevices(res.devices || []);
      setNotice('Revoked device removed from this list. Pair again if that iPhone or iPad should reconnect.');
    } catch (err: any) {
      setError(err?.message || 'Could not remove revoked device');
    }
  };

  const handleForgetRevoked = async () => {
    setError('');
    setNotice('');
    try {
      const res = await apiRequest<any>('/api/companion/devices/forget-revoked', {
        method: 'POST',
        skipEpochHeaders: true,
      });
      setDevices(res.devices || []);
      setNotice('Revoked devices removed from this list. Pair again if any of them should reconnect.');
    } catch (err: any) {
      setError(err?.message || 'Could not clear revoked devices');
    }
  };

  if (!remote) {
    return <div className="content-scroll"><h1>Companion Devices</h1><p>{error || 'Loading…'}</p></div>;
  }

  return (
    <div className="content-scroll">
      <h1>Companion Devices</h1>
      <p style={{ color: 'var(--text-secondary)', marginTop: 4 }}>
        Pair iPhone and iPad devices over your local network with TLS certificate pinning and per-device revocation.
      </p>

      {notice && <div className="panel panel-notice">{notice}</div>}
      {error && <div className="panel panel-danger">{error}</div>}
      {remote.last_error && (
        <div className="panel panel-warn">
          Recoverable listener error: {remote.last_error}
        </div>
      )}

      {/* Companion Login Credentials */}
      <div className="panel">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8, flexWrap: 'wrap', gap: 8 }}>
          <h3>1. Companion Login Credentials</h3>
          {remote.credentials_configured && <span className="badge badge-green">Configured</span>}
        </div>
        {!remote.credentials_configured && (
          <div className="panel panel-warn" style={{ marginBottom: 10, fontSize: 12.5 }}>
            Set a companion username and password before pairing and signing in from your iPhone or iPad.
          </div>
        )}
        <form onSubmit={handleSaveCreds} style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <input type="text" placeholder="Username" value={username} onChange={(e) => setUsername(e.target.value)} required style={{ flex: '1 1 180px' }} />
          <div className="password-field-wrap" style={{ flex: '1 1 220px' }}>
            <input
              type={showPassword ? 'text' : 'password'}
              placeholder={remote.credentials_configured ? 'New password (min 6 chars)' : 'Set password (min 6 chars)'}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
              minLength={6}
            />
            <button
              type="button"
              className="password-eye-btn"
              onClick={() => setShowPassword((v) => !v)}
              aria-label={showPassword ? 'Hide companion password' : 'Show companion password'}
            >
              {showPassword ? <EyeOff size={15} /> : <Eye size={15} />}
            </button>
          </div>
          <button type="submit" className="btn-primary">Save credentials</button>
        </form>
      </div>

      {/* Pair Another Device */}
      <div className="panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
          <h3>2. Pair iPhone / iPad</h3>
          <button className="btn-primary" disabled={pairingBusy} onClick={handleStartPairing}>
            <QrCode size={14} /> Pair another device
          </button>
        </div>

        {!remote.credentials_configured && (
          <div className="panel panel-warn" style={{ marginBottom: 10, fontSize: 12.5 }}>
            Tip: Save a Companion username &amp; password above first so your iPhone/iPad pre-fills your username right after scanning.
          </div>
        )}

        {pairing && (
          <div className="glass-well" style={{ display: 'grid', gridTemplateColumns: '198px 1fr', gap: 16, alignItems: 'center', padding: 14 }}>
            <div className="qr-glass-frame">
              <img src={pairing.qr_data_url} alt="Companion Pairing QR Code" style={{ width: 170, height: 170, borderRadius: 8, display: 'block' }} />
            </div>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontWeight: 600, marginBottom: 6 }}>
                Scan with vHotpot Companion or paste this pairing link:
                {pairingRemainingSec > 0 ? (
                  <span className="badge badge-green" style={{ marginLeft: 8 }}>
                    Expires in <AnimatedNumber value={Math.floor(pairingRemainingSec / 60)} />:
                    <AnimatedNumber value={pairingRemainingSec % 60} format={{ minimumIntegerDigits: 2 }} />
                  </span>
                ) : (
                  <span className="badge badge-danger" style={{ marginLeft: 8 }}>Expired — generate a new code</span>
                )}
              </div>
              <textarea readOnly rows={3} value={pairing.pairing_link} style={{ width: '100%', fontSize: 11.5 }} />
              <div style={{ marginTop: 8 }}>
                <CopyButton
                  value={pairing.pairing_link}
                  idleLabel="Copy pairing link"
                  copiedLabel="Copied!"
                  onError={(message) => setError(message || 'Could not copy pairing link. Select and copy it manually.')}
                />
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Remote Listener Toggle & Adapter/Port */}
      <div className="panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            {remote.running ? <Wifi size={20} color="var(--system-green)" /> : <WifiOff size={20} color="var(--text-muted)" />}
            <div>
              <strong>LAN Companion Listener</strong>
              <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                {remote.running
                  ? `Listening on https://${remote.active_host}:${remote.active_port} (Bonjour: ${remote.bonjour_name})`
                  : 'Remote access is off (saved across launches)'}
              </div>
            </div>
          </div>
          <button
            className={remote.enabled_pref ? 'btn-danger' : 'btn-primary'}
            onClick={() => updateSettings({ enabled: !remote.enabled_pref })}
            disabled={settingsBusy}
            data-testid="companion-toggle-btn"
          >
            {remote.enabled_pref ? 'Turn remote access off' : 'Enable remote access'}
          </button>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 10, marginBottom: 12 }}>
          <label>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>Network Adapter</div>
            <select value={bindHost} onChange={(e) => setBindHost(e.target.value)} style={{ width: '100%' }}>
              {(remote.adapters || []).map((ad: any) => (
                <option key={`${ad.name}-${ad.ip}`} value={ad.ip}>{ad.label}</option>
              ))}
            </select>
          </label>
          <label>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>HTTPS Port</div>
            <input
              type="number"
              min={1024}
              max={65535}
              value={port || ''}
              onChange={(e) => {
                const raw = e.target.value.trim();
                if (!raw) {
                  setPort(0);
                  return;
                }
                const parsed = Number(raw);
                if (Number.isFinite(parsed)) setPort(parsed);
              }}
              style={{ width: '100%' }}
            />
          </label>
          <label>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>Bonjour Name</div>
            <input type="text" value={bonjourName} onChange={(e) => setBonjourName(e.target.value)} style={{ width: '100%' }} />
          </label>
        </div>

        <div className="apple-group" style={{ marginBottom: 12 }}>
          <label className="apple-row" style={{ cursor: 'pointer' }}>
            <span className="apple-row-label">
              <span>
                <strong>HTTP Stream Compatibility</strong>
                <span className="apple-row-hint">
                  Allow unencrypted HTTP stream playback on trusted Wi-Fi (off by default; HTTPS is always default).
                </span>
              </span>
            </span>
            <input
              type="checkbox"
              checked={Boolean(remote.allow_insecure_http_stream)}
              disabled={settingsBusy}
              onChange={(e) => updateSettings({ allow_insecure_http_stream: e.target.checked })}
            />
          </label>

          <div className="apple-row" style={{ flexWrap: 'wrap' }}>
            <label htmlFor="minimize-to-tray-cb" className="apple-row-label" style={{ cursor: 'pointer' }}>
              <span>
                <strong>Minimize to System Tray (Server Mode)</strong>
                <span className="apple-row-hint">
                  Keep vHotpot running in the tray when minimized so iPhone/iPad stays connected.
                </span>
              </span>
            </label>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              {isTauriEnv() && (
                <button type="button" onClick={() => hideToTrayNative()} style={{ padding: '5px 10px', fontSize: 12 }}>
                  <Minimize2 size={13} /> Hide now
                </button>
              )}
              <input
                id="minimize-to-tray-cb"
                type="checkbox"
                data-testid="minimize-to-tray-toggle"
                checked={Boolean(remote.minimize_to_tray)}
                disabled={settingsBusy}
                onChange={(e) => updateSettings({ minimize_to_tray: e.target.checked })}
              />
            </div>
          </div>

          {firewall && firewall.supported && (
            <div className="apple-row" style={{ flexWrap: 'wrap' }}>
              <span className="apple-row-label">
                <ShieldCheck size={16} color={firewall.configured ? 'var(--system-green)' : 'var(--text-muted)'} />
                <span>
                  <strong>Windows Firewall ({(firewall.ports || []).join(', ')})</strong>
                  <span className="apple-row-hint">
                    {firewall.configured ? 'Allowed on Private & Domain networks' : 'Inbound port not yet allowed — iOS may time out'}
                  </span>
                </span>
              </span>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <button
                  type="button"
                  onClick={() => {
                    apiRequest<any>('/api/companion/firewall', { skipEpochHeaders: true })
                      .then((fw) => {
                        setFirewall(fw);
                        setNotice(fw?.configured ? 'Windows Firewall rule verified.' : 'Windows Firewall rule is not yet allowed.');
                      })
                      .catch((err: any) => setError(err?.message || 'Could not check Windows Firewall status'));
                  }}
                >
                  Refresh status
                </button>
                {!firewall.configured && (
                  <button type="button" onClick={handleAllowFirewall}>
                    Allow Port
                  </button>
                )}
              </div>
            </div>
          )}
        </div>

        {(bindHost !== (remote.bind_host || '0.0.0.0') || port !== (remote.port || 8443) || bonjourName !== (remote.bonjour_name || 'vHotpot PC')) && (
          <div className="panel panel-warn" style={{ marginBottom: 10, fontSize: 12.5 }}>
            Network changes are not saved yet. Apply them before pairing a device.
          </div>
        )}
        <button
          className="btn-primary"
          disabled={settingsBusy}
          onClick={() => updateSettings({ bind_host: bindHost, port, bonjour_name: bonjourName })}
        >
          Apply network settings
        </button>

        <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 10, wordBreak: 'break-all' }}>
          Pinned TLS Cert SHA-256: <code>{remote.cert_sha256}</code>
        </div>
        {Array.isArray(remote.reachable_ips) && remote.reachable_ips.length > 0 && (
          <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 6 }}>
            Physical LAN addresses:{' '}
            {remote.reachable_ips.map((ip: string) => (
              <code key={ip} style={{ marginRight: 8, fontWeight: ip === remote.active_host ? 700 : 400 }}>
                https://{ip}:{remote.active_port}
              </code>
            ))}
          </div>
        )}
      </div>

      {/* Trusted Devices List */}
      <div className="panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 10 }}>
          <h3 style={{ marginBottom: 0 }}>Paired Devices ({devices.length})</h3>
          {devices.some((d) => d.revoked) && (
            <button type="button" onClick={handleForgetRevoked}>
              <Trash2 size={13} /> Clear revoked devices
            </button>
          )}
        </div>
        {devices.length === 0 && <div style={{ color: 'var(--text-muted)' }}>No companion devices paired yet.</div>}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {devices.map((d) => (
            <div
              key={d.device_id}
              className="glass-well"
              style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Smartphone size={18} />
                <div>
                  <strong>{d.name}</strong> ({d.model} · {d.platform}){' '}
                  {d.revoked ? (
                    <span className="badge badge-danger">Revoked</span>
                  ) : d.connected ? (
                    <span className="badge badge-green">Active session</span>
                  ) : (
                    <span className="badge">Trusted</span>
                  )}
                  <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>ID: {d.device_id}</div>
                </div>
              </div>
              {!d.revoked ? (
                <button className="btn-danger" onClick={() => handleRevoke(d.device_id)}>
                  <ShieldOff size={13} /> Revoke device
                </button>
              ) : (
                <button type="button" onClick={() => handleForget(d.device_id)}>
                  <Trash2 size={13} /> Remove from list
                </button>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
