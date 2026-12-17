import { useEffect, useState, type FormEvent } from "react";
import { api } from "../api/client";
import { useAsync } from "../hooks/useAsync";
import { useAuth } from "../hooks/useAuth";
import { ErrorBox } from "../components/ErrorBox";
import { fmtTime } from "../components/format";
import type { Role, RuntimeSettings } from "../types/api";

export function SettingsPage() {
  const remote = useAsync(() => api.settings(), []);
  const [s, setS] = useState<RuntimeSettings | null>(null);
  const [smtpPassword, setSmtpPassword] = useState("");
  const [webhookSecret, setWebhookSecret] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (remote.data) setS(remote.data);
  }, [remote.data]);

  if (!s) return <div className="page"><h1>Settings</h1><ErrorBox error={remote.error} /></div>;

  const upd = (fn: (d: RuntimeSettings) => void) => {
    const copy = structuredClone(s);
    fn(copy);
    setS(copy);
  };

  async function save(e: FormEvent) {
    e.preventDefault();
    if (!s) return;
    setError(null);
    setMsg(null);
    const { has_password: _hp, ...email } = s.alerts.email;
    const { has_secret: _hs, ...webhook } = s.alerts.webhook;
    void _hp;
    void _hs;
    const patch = {
      detection: s.detection,
      privacy: s.privacy,
      alerts: {
        ...s.alerts,
        email: { ...email, ...(smtpPassword ? { password: smtpPassword } : {}) },
        webhook: { ...webhook, ...(webhookSecret ? { secret: webhookSecret } : {}) },
      },
    };
    try {
      setS(await api.updateSettings(patch));
      setSmtpPassword("");
      setWebhookSecret("");
      setMsg("Settings saved.");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function testNotify() {
    setError(null);
    try {
      const r = await api.testNotification();
      setMsg(r.results.length ? r.results.map((x) => `${x.channel}: ${x.ok ? "sent" : `failed (${x.error})`}`).join("; ") : r.message ?? "No channel enabled");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  const d = s.detection;
  const p = s.privacy;
  const em = s.alerts.email;
  const wh = s.alerts.webhook;
  const num = (v: string) => Number(v);

  return (
    <div className="page">
      <h1>Settings</h1>
      <form onSubmit={save}>
        <section className="card form-grid">
          <h2 className="full">Detection & event rules</h2>
          <label>Minimum model score to count an observation
            <input type="number" step={0.01} min={0} max={1} value={d.min_score} onChange={(e) => upd((x) => { x.detection.min_score = num(e.target.value); })} /></label>
          <label>Observations required to confirm
            <input type="number" min={1} max={100} value={d.confirm_observations} onChange={(e) => upd((x) => { x.detection.confirm_observations = num(e.target.value); })} /></label>
          <label>Confirmation window (s)
            <input type="number" step={0.5} min={0.5} value={d.confirm_window_s} onChange={(e) => upd((x) => { x.detection.confirm_window_s = num(e.target.value); })} /></label>
          <label>Single-frame high score (preserve for review)
            <input type="number" step={0.01} min={0} max={1} value={d.high_score_single_frame} onChange={(e) => upd((x) => { x.detection.high_score_single_frame = num(e.target.value); })} /></label>
          <label>Event timeout / dedup window (s)
            <input type="number" step={1} min={1} value={d.event_timeout_s} onChange={(e) => upd((x) => { x.detection.event_timeout_s = num(e.target.value); })} /></label>
        </section>

        <section className="card form-grid">
          <h2 className="full">Privacy & evidence retention</h2>
          <label className="check"><input type="checkbox" checked={p.store_evidence} onChange={(e) => upd((x) => { x.privacy.store_evidence = e.target.checked; })} /> Store evidence snapshots</label>
          <label>Evidence retention (days)
            <input type="number" min={1} max={3650} value={p.evidence_retention_days} onChange={(e) => upd((x) => { x.privacy.evidence_retention_days = num(e.target.value); })} /></label>
          <label className="check"><input type="checkbox" checked={p.keep_reviewed_positive_evidence} onChange={(e) => upd((x) => { x.privacy.keep_reviewed_positive_evidence = e.target.checked; })} /> Keep evidence for verified/escalated incidents past retention</label>
          <label>Max snapshot width (px)
            <input type="number" min={320} max={7680} value={p.snapshot_max_width} onChange={(e) => upd((x) => { x.privacy.snapshot_max_width = num(e.target.value); })} /></label>
        </section>

        <section className="card form-grid">
          <h2 className="full">Notifications</h2>
          <p className="muted small full">In-app notifications are always on. External channels are off by default and never contact emergency services. Notifications contain an incident reference that requires login, never an image.</p>
          <label className="check"><input type="checkbox" checked={s.alerts.include_simulated} onChange={(e) => upd((x) => { x.alerts.include_simulated = e.target.checked; })} /> Also send simulated (demo) incidents</label>
          <h3 className="full">Email (SMTP)</h3>
          <label className="check"><input type="checkbox" checked={em.enabled} onChange={(e) => upd((x) => { x.alerts.email.enabled = e.target.checked; })} /> Enabled</label>
          <label>SMTP host<input value={em.smtp_host} onChange={(e) => upd((x) => { x.alerts.email.smtp_host = e.target.value; })} /></label>
          <label>Port<input type="number" value={em.smtp_port} onChange={(e) => upd((x) => { x.alerts.email.smtp_port = num(e.target.value); })} /></label>
          <label>Security
            <select value={em.security} onChange={(e) => upd((x) => { x.alerts.email.security = e.target.value as "starttls" | "ssl" | "none"; })}>
              <option value="starttls">STARTTLS</option><option value="ssl">SSL/TLS</option><option value="none">None (not recommended)</option>
            </select></label>
          <label>Username<input value={em.username} onChange={(e) => upd((x) => { x.alerts.email.username = e.target.value; })} autoComplete="off" /></label>
          <label>Password {em.has_password && <span className="muted small">(stored — leave blank to keep)</span>}
            <input type="password" value={smtpPassword} onChange={(e) => setSmtpPassword(e.target.value)} autoComplete="new-password" /></label>
          <label>From<input value={em.from_addr} onChange={(e) => upd((x) => { x.alerts.email.from_addr = e.target.value; })} /></label>
          <label>To (comma-separated)<input value={em.to_addrs.join(", ")} onChange={(e) => upd((x) => { x.alerts.email.to_addrs = e.target.value.split(",").map((t) => t.trim()).filter(Boolean); })} /></label>
          <h3 className="full">Webhook (HMAC-SHA256 signed)</h3>
          <label className="check"><input type="checkbox" checked={wh.enabled} onChange={(e) => upd((x) => { x.alerts.webhook.enabled = e.target.checked; })} /> Enabled</label>
          <label>URL<input value={wh.url} onChange={(e) => upd((x) => { x.alerts.webhook.url = e.target.value; })} placeholder="https://…" /></label>
          <label>Signing secret {wh.has_secret && <span className="muted small">(stored — leave blank to keep)</span>}
            <input type="password" value={webhookSecret} onChange={(e) => setWebhookSecret(e.target.value)} autoComplete="new-password" /></label>
          <label>Timeout (s)<input type="number" min={1} max={60} value={wh.timeout_s} onChange={(e) => upd((x) => { x.alerts.webhook.timeout_s = num(e.target.value); })} /></label>
        </section>
        <ErrorBox error={error} />
        {msg && <div className="ok-box">{msg}</div>}
        <div className="row-gap">
          <button className="btn btn-primary" type="submit">Save settings</button>
          <button className="btn" type="button" onClick={() => void testNotify()}>Send test notification</button>
        </div>
      </form>
      <UsersSection />
      <AuditSection />
    </div>
  );
}

function UsersSection() {
  const { user: me } = useAuth();
  const users = useAsync(() => api.users(), []);
  const [u, setU] = useState({ username: "", password: "", role: "viewer" as Role });
  const [error, setError] = useState<string | null>(null);

  async function act(fn: () => Promise<unknown>) {
    setError(null);
    try {
      await fn();
      users.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <section className="card">
      <h2>Users</h2>
      <table>
        <thead><tr><th>User</th><th>Role</th><th>Active</th><th>Last login</th></tr></thead>
        <tbody>
          {users.data?.map((x) => (
            <tr key={x.id}>
              <td>{x.username}</td>
              <td>
                <select value={x.role} disabled={x.id === me?.id} onChange={(e) => void act(() => api.updateUser(x.id, { role: e.target.value as Role }))}>
                  <option value="viewer">viewer</option><option value="operator">operator</option><option value="admin">admin</option>
                </select>
              </td>
              <td><input type="checkbox" checked={x.is_active} disabled={x.id === me?.id} onChange={(e) => void act(() => api.updateUser(x.id, { is_active: e.target.checked }))} /></td>
              <td>{fmtTime(x.last_login_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <form className="inline-form" onSubmit={(e) => { e.preventDefault(); void act(async () => { await api.createUser(u.username, u.password, u.role); setU({ username: "", password: "", role: "viewer" }); }); }}>
        <input placeholder="username" value={u.username} onChange={(e) => setU({ ...u, username: e.target.value })} required />
        <input placeholder="password (12+ chars)" type="password" value={u.password} onChange={(e) => setU({ ...u, password: e.target.value })} autoComplete="new-password" required />
        <select value={u.role} onChange={(e) => setU({ ...u, role: e.target.value as Role })}>
          <option value="viewer">viewer</option><option value="operator">operator</option><option value="admin">admin</option>
        </select>
        <button className="btn" type="submit">Add user</button>
      </form>
      <ErrorBox error={error} />
    </section>
  );
}

function AuditSection() {
  const audit = useAsync(() => api.audit(50), []);
  return (
    <section className="card">
      <h2>Recent audit log</h2>
      <ol className="timeline">
        {audit.data?.map((a) => (
          <li key={a.id}>
            <span className="mono small">{fmtTime(a.timestamp)}</span> <strong>{a.action}</strong> by {a.actor}
            {a.target_type && <span className="muted small"> · {a.target_type} {a.target_id}</span>}
          </li>
        ))}
      </ol>
    </section>
  );
}
