import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { api, type CameraInput } from "../api/client";
import { useAsync } from "../hooks/useAsync";
import { useLiveRefresh } from "../hooks/useEventStream";
import { useAuth } from "../hooks/useAuth";
import { CameraStatusBadge } from "../components/Badges";
import { ErrorBox } from "../components/ErrorBox";
import type { Camera, CameraTestResult, SourceType } from "../types/api";

const EMPTY: CameraInput = { name: "", source_type: "file", uri: "", sample_fps: 2, enabled: true, loop_file: false };

export function CamerasPage() {
  const { can } = useAuth();
  const cams = useAsync(() => api.cameras(), [], 5000);
  useLiveRefresh(["camera."], () => cams.reload());
  const [error, setError] = useState<string | null>(null);
  const [tests, setTests] = useState<Record<number, CameraTestResult | "running">>({});
  const [showForm, setShowForm] = useState(false);

  async function act(fn: () => Promise<unknown>) {
    setError(null);
    try {
      await fn();
      cams.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function test(c: Camera) {
    setTests((t) => ({ ...t, [c.id]: "running" }));
    try {
      const r = await api.testCamera(c.id);
      setTests((t) => ({ ...t, [c.id]: r }));
    } catch (e) {
      setTests((t) => ({ ...t, [c.id]: { ok: false, message: String(e), width: null, height: null, fps: null, backend: null, elapsed_ms: null } }));
    }
  }

  return (
    <div className="page">
      <div className="page-head">
        <h1>Cameras</h1>
        {can("manage_cameras") && (
          <button className="btn btn-primary" onClick={() => setShowForm((v) => !v)}>
            {showForm ? "Close" : "Add camera"}
          </button>
        )}
      </div>
      <ErrorBox error={error ?? cams.error} />
      {showForm && <CameraForm onDone={() => { setShowForm(false); cams.reload(); }} />}
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Name</th>
              <th>Source</th>
              <th>Status</th>
              <th>Sampling</th>
              <th>Read FPS</th>
              <th>Dropped</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {cams.data?.length === 0 && (
              <tr>
                <td colSpan={7} className="muted">No cameras configured.</td>
              </tr>
            )}
            {cams.data?.map((c) => {
              const t = tests[c.id];
              return (
                <tr key={c.id}>
                  <td>
                    <Link to={`/cameras/${c.id}`}>{c.name}</Link>
                    {c.location && <div className="muted small">{c.location}</div>}
                  </td>
                  <td>
                    <span className="mono small">{c.source_type}: {c.uri}</span>
                    {c.has_credentials && <div className="muted small">credentials stored (encrypted)</div>}
                  </td>
                  <td>
                    <CameraStatusBadge status={c.enabled ? c.status : "disabled"} />
                    {c.last_error && <div className="error-text small">{c.last_error}</div>}
                    {t && t !== "running" && (
                      <div className={t.ok ? "ok-text small" : "error-text small"}>
                        Test: {t.message}
                        {t.ok && ` (${t.width}×${t.height}, ${t.backend}, ${t.elapsed_ms} ms)`}
                      </div>
                    )}
                    {t === "running" && <div className="muted small">Testing…</div>}
                  </td>
                  <td>{c.sample_fps} fps</td>
                  <td>{c.runtime.measured_read_fps ?? "—"}</td>
                  <td>{c.runtime.frames_dropped ?? "—"}</td>
                  <td className="actions">
                    {can("operate_cameras") && (
                      <>
                        <button className="btn btn-small" onClick={() => void test(c)}>Test</button>
                        {c.runtime.status === "stopped" || c.runtime.status === "completed" || c.runtime.status === "error" ? (
                          <button className="btn btn-small" onClick={() => void act(() => api.startCamera(c.id))}>Start</button>
                        ) : (
                          <button className="btn btn-small" onClick={() => void act(() => api.stopCamera(c.id))}>Stop</button>
                        )}
                      </>
                    )}
                    {can("manage_cameras") && (
                      <button
                        className="btn btn-small btn-danger"
                        onClick={() => {
                          if (window.confirm(`Delete camera "${c.name}"? Incidents are kept.`)) void act(() => api.deleteCamera(c.id));
                        }}
                      >
                        Delete
                      </button>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function CameraForm({ onDone }: { onDone: () => void }) {
  const [f, setF] = useState<CameraInput>(EMPTY);
  const [error, setError] = useState<string | null>(null);
  const media = useAsync(() => api.media(), []);
  const set = <K extends keyof CameraInput>(k: K, v: CameraInput[K]) => setF((x) => ({ ...x, [k]: v }));

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    const body: CameraInput = { ...f };
    if (body.source_type !== "rtsp") {
      delete body.username;
      delete body.password;
    }
    try {
      await api.createCamera(body);
      onDone();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <form className="card form-grid" onSubmit={submit} aria-label="Add camera">
      <label>
        Name
        <input value={f.name} onChange={(e) => set("name", e.target.value)} required maxLength={128} />
      </label>
      <label>
        Location
        <input value={f.location ?? ""} onChange={(e) => set("location", e.target.value)} maxLength={256} />
      </label>
      <label>
        Source type
        <select value={f.source_type} onChange={(e) => setF({ ...f, source_type: e.target.value as SourceType, uri: "" })}>
          <option value="file">Local video file</option>
          <option value="rtsp">RTSP stream</option>
          <option value="usb">USB / built-in camera</option>
        </select>
      </label>
      {f.source_type === "file" && (
        <label>
          Video file (in media directory)
          <select value={f.uri} onChange={(e) => set("uri", e.target.value)} required>
            <option value="">Select…</option>
            {media.data?.files.map((m) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
        </label>
      )}
      {f.source_type === "rtsp" && (
        <>
          <label>
            RTSP URL
            <input value={f.uri} onChange={(e) => set("uri", e.target.value)} placeholder="rtsp://192.168.1.20:554/stream1" required />
          </label>
          <label>
            Username
            <input value={f.username ?? ""} onChange={(e) => set("username", e.target.value)} autoComplete="off" />
          </label>
          <label>
            Password
            <input type="password" value={f.password ?? ""} onChange={(e) => set("password", e.target.value)} autoComplete="new-password" />
          </label>
        </>
      )}
      {f.source_type === "usb" && (
        <label>
          Device index
          <input value={f.uri} onChange={(e) => set("uri", e.target.value)} placeholder="0" required />
        </label>
      )}
      <label>
        Sampling rate (frames/s sent to the detector)
        <input type="number" min={0.1} max={30} step={0.1} value={f.sample_fps} onChange={(e) => set("sample_fps", Number(e.target.value))} />
      </label>
      <label className="check">
        <input type="checkbox" checked={f.enabled} onChange={(e) => set("enabled", e.target.checked)} /> Start immediately
      </label>
      {f.source_type === "file" && (
        <label className="check">
          <input type="checkbox" checked={f.loop_file} onChange={(e) => set("loop_file", e.target.checked)} /> Loop file
        </label>
      )}
      <ErrorBox error={error} />
      <div>
        <button className="btn btn-primary" type="submit">Save camera</button>
      </div>
      <p className="muted small full">
        Only connect cameras you are authorized to monitor. Credentials are encrypted at rest and never shown again.
      </p>
    </form>
  );
}
