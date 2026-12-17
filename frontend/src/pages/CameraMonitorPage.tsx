import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import { useAsync } from "../hooks/useAsync";
import { useLiveRefresh } from "../hooks/useEventStream";
import { CameraStatusBadge, SimulatedBadge, StateBadge } from "../components/Badges";
import { ErrorBox } from "../components/ErrorBox";
import { categoryLabel, fmtScore, fmtTime } from "../components/format";

export function CameraMonitorPage() {
  const id = Number(useParams().id);
  const cam = useAsync(() => api.camera(id), [id], 3000);
  const incs = useAsync(() => api.incidents({ camera_id: id, limit: 10 }), [id]);
  useLiveRefresh(["incident."], () => incs.reload());
  const [tick, setTick] = useState(0);
  const [imgOk, setImgOk] = useState(true);
  const running = cam.data?.runtime.status === "online";

  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => setTick((x) => x + 1), 1000);
    return () => clearInterval(t);
  }, [running]);

  const c = cam.data;
  const r = c?.runtime;
  return (
    <div className="page">
      <p><Link to="/cameras">← Cameras</Link></p>
      <ErrorBox error={cam.error} />
      {c && (
        <>
          <div className="page-head">
            <h1>{c.name}</h1>
            <CameraStatusBadge status={c.status} />
          </div>
          <div className="two-col">
            <section className="card">
              <h2>Latest frame</h2>
              {running ? (
                <img
                  className="snapshot"
                  src={api.snapshotUrl(id, tick)}
                  alt={`Latest frame from ${c.name}`}
                  onLoad={() => setImgOk(true)}
                  onError={() => setImgOk(false)}
                />
              ) : (
                <div className="evidence-empty">Camera is not streaming ({c.status}).</div>
              )}
              {running && !imgOk && <p className="muted small">Waiting for first frame…</p>}
              <p className="muted small">Real frames from the camera worker, refreshed about once per second. Not a video stream.</p>
            </section>
            <section className="card">
              <h2>Stream statistics</h2>
              <dl className="kv">
                <dt>Source</dt><dd className="mono small">{c.source_type}: {c.uri}</dd>
                <dt>Resolution</dt><dd>{r?.resolution ?? "—"}</dd>
                <dt>Source FPS</dt><dd>{r?.source_fps ?? "—"}</dd>
                <dt>Read FPS (measured)</dt><dd>{r?.measured_read_fps ?? "—"}</dd>
                <dt>Detector sampling</dt><dd>{c.sample_fps} fps</dd>
                <dt>Frames read / sampled</dt><dd>{r?.frames_read ?? 0} / {r?.frames_sampled ?? 0}</dd>
                <dt>Frames dropped (queue full)</dt><dd>{r?.frames_dropped ?? 0}</dd>
                <dt>Queue depth (max)</dt><dd>{r?.queue_depth ?? 0} ({r?.queue_high_water ?? 0})</dd>
                <dt>Reconnects</dt><dd>{r?.reconnects ?? 0}{r?.last_reconnect_s != null ? ` (last ${r.last_reconnect_s}s)` : ""}</dd>
                <dt>Backend</dt><dd>{r?.backend ?? "—"}</dd>
                <dt>Last frame</dt><dd>{fmtTime(r?.last_frame_at)}</dd>
              </dl>
              {c.last_error && <p className="error-text small">{c.last_error}</p>}
            </section>
          </div>
          <section className="card">
            <h2>Recent incidents on this camera</h2>
            {incs.data?.items.length === 0 && <p className="muted">None.</p>}
            <ul className="incident-list">
              {incs.data?.items.map((i) => (
                <li key={i.id}>
                  <Link to={`/incidents/${i.id}`}>#{i.id} {categoryLabel(i.category)}</Link>
                  <span className="row-meta">
                    {i.is_simulated && <SimulatedBadge />} <StateBadge state={i.state} />
                    <span className="muted small">score {fmtScore(i.model_score)} · {fmtTime(i.first_seen_at)}</span>
                  </span>
                </li>
              ))}
            </ul>
          </section>
        </>
      )}
    </div>
  );
}
