import { api } from "../api/client";
import { useAsync } from "../hooks/useAsync";
import { ErrorBox } from "../components/ErrorBox";
import { fmtBytes } from "../components/format";
import { CameraStatusBadge } from "../components/Badges";

export function SystemPage() {
  const sys = useAsync(() => api.system(), [], 5000);
  const cams = useAsync(() => api.cameras(), [], 5000);
  const s = sys.data;
  const d = s?.detector;
  const rt = (s?.runtime ?? {}) as Record<string, unknown>;
  return (
    <div className="page">
      <h1>System health</h1>
      <ErrorBox error={sys.error} />
      {s && (
        <div className="two-col">
          <section className="card">
            <h2>Detector</h2>
            {d?.is_simulated && <p className="error-text">DEMO mock detector — simulated detections only.</p>}
            <dl className="kv">
              <dt>State</dt><dd>{d?.state}</dd>
              <dt>Type</dt><dd>{d?.detector_type}</dd>
              <dt>Model</dt><dd>{d?.model_name ?? "—"} {d?.model_version ?? ""}</dd>
              <dt>Validation status</dt><dd>{d?.validation_status ?? "—"}</dd>
              <dt>Classes</dt><dd>{d?.classes.join(", ") || "—"}</dd>
              <dt>Requested providers</dt><dd className="mono small">{d?.requested_providers.join(", ") || "—"}</dd>
              <dt>Active providers (ORT session)</dt><dd className="mono small">{d?.active_providers.join(", ") || "—"}</dd>
              <dt>Available providers</dt><dd className="mono small">{(rt.available_providers as string[] | undefined)?.join(", ") ?? "—"}</dd>
              <dt>Message</dt><dd className="small">{d?.message ?? "—"}</dd>
            </dl>
            <p className="muted small">An active CoreML provider means ONNX Runtime registered it; individual operators may still run on CPU.</p>
          </section>
          <section className="card">
            <h2>Inference scheduler</h2>
            <dl className="kv">
              <dt>Running</dt><dd>{String(s.scheduler?.running)}</dd>
              <dt>Frames processed</dt><dd>{s.scheduler?.frames_processed}</dd>
              <dt>Skipped (no model)</dt><dd>{s.scheduler?.frames_skipped_no_model}</dd>
              <dt>Latency p50 / p95</dt><dd>{s.scheduler?.latency_ms_p50 ?? "—"} / {s.scheduler?.latency_ms_p95 ?? "—"} ms ({s.scheduler?.latency_samples} samples)</dd>
              <dt>Inference FPS (10 s)</dt><dd>{s.scheduler?.inference_fps_10s ?? "—"}</dd>
              <dt>Queue backlog</dt><dd>{s.scheduler?.queue_backlog}</dd>
              <dt>Frames dropped (all cameras)</dt><dd>{s.scheduler?.frames_dropped_total}</dd>
              <dt>Errors</dt><dd>{s.scheduler?.errors}</dd>
              <dt>Active events</dt><dd>{s.event_engine.active_events}</dd>
            </dl>
          </section>
          <section className="card">
            <h2>Runtime</h2>
            <dl className="kv">
              <dt>Version</dt><dd>{s.version}</dd>
              <dt>Platform</dt><dd className="small">{String(rt.platform ?? "—")}</dd>
              <dt>Python</dt><dd>{String(rt.python ?? "—")}</dd>
              <dt>ONNX Runtime</dt><dd>{String(rt.onnxruntime_version ?? "—")}</dd>
              <dt>OpenCV</dt><dd>{String(rt.opencv_version ?? "—")}</dd>
              <dt>OpenCV stream backends</dt><dd className="small">{(rt.opencv_stream_backends as string[] | undefined)?.join(", ") ?? "—"}</dd>
              <dt>Evidence storage free</dt><dd>{fmtBytes(s.storage.evidence_free_bytes)} of {fmtBytes(s.storage.evidence_total_bytes)}</dd>
              <dt>Alerts sent / failed</dt><dd>{s.alerts.sent} / {s.alerts.failed}</dd>
              <dt>Live-update subscribers</dt><dd>{s.sse_subscribers}</dd>
            </dl>
          </section>
          <section className="card">
            <h2>Cameras</h2>
            <table>
              <thead><tr><th>Camera</th><th>Status</th><th>Read FPS</th><th>Dropped</th><th>Reconnects</th></tr></thead>
              <tbody>
                {cams.data?.map((c) => (
                  <tr key={c.id}>
                    <td>{c.name}</td>
                    <td><CameraStatusBadge status={c.status} /></td>
                    <td>{c.runtime.measured_read_fps ?? "—"}</td>
                    <td>{c.runtime.frames_dropped ?? "—"}</td>
                    <td>{c.runtime.reconnects ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </div>
      )}
    </div>
  );
}
