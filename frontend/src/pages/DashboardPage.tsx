import { Link } from "react-router-dom";
import { api } from "../api/client";
import { useAsync } from "../hooks/useAsync";
import { useEventStream, useLiveRefresh } from "../hooks/useEventStream";
import { StatCard } from "../components/StatCard";
import { SimulatedBadge, StateBadge } from "../components/Badges";
import { ErrorBox } from "../components/ErrorBox";
import { categoryLabel, fmtScore, fmtTime } from "../components/format";

export function DashboardPage() {
  const system = useAsync(() => api.system(), [], 10000);
  const summary = useAsync(() => api.incidentSummary(), [], 30000);
  const latest = useAsync(() => api.incidents({ limit: 8 }), [], 30000);
  const { recent } = useEventStream();
  useLiveRefresh(["incident."], () => {
    summary.reload();
    latest.reload();
  });
  useLiveRefresh(["camera."], () => system.reload());

  const s = system.data;
  const det = s?.detector;
  const modelTone = det?.state === "ready" ? (det.is_simulated ? "warn" : "ok") : "danger";
  const modelValue = det ? (det.is_simulated ? "DEMO (mock)" : det.state) : "—";

  return (
    <div className="page">
      <h1>Dashboard</h1>
      <ErrorBox error={system.error ?? summary.error} />
      <div className="stat-grid">
        <StatCard label="Cameras online" value={s ? `${s.cameras.online} / ${s.cameras.enabled}` : "—"} tone="ok" />
        <StatCard label="Cameras offline" value={s?.cameras.offline ?? "—"} tone={s && s.cameras.offline > 0 ? "danger" : "muted"} />
        <StatCard
          label="Unreviewed incidents"
          value={summary.data?.unreviewed ?? "—"}
          tone={summary.data && summary.data.unreviewed > 0 ? "danger" : "muted"}
          hint="New candidate detections awaiting human review"
        />
        <StatCard label="Incident history" value={summary.data?.total ?? "—"} hint={summary.data ? `${summary.data.simulated_total} simulated` : undefined} />
        <StatCard
          label="Model"
          value={modelValue}
          tone={modelTone}
          hint={det?.is_simulated ? "Simulated detections only" : det?.validation_status ? `validation: ${det.validation_status}` : det?.message ?? undefined}
        />
        <StatCard
          label="Inference latency (p50 / p95)"
          value={s?.scheduler?.latency_ms_p50 != null ? `${s.scheduler.latency_ms_p50} / ${s.scheduler.latency_ms_p95} ms` : "—"}
          hint={s?.scheduler ? `${s.scheduler.frames_processed} frames processed` : undefined}
        />
      </div>

      <div className="two-col">
        <section className="card">
          <div className="card-head">
            <h2>Latest incidents</h2>
            <Link to="/incidents">All incidents →</Link>
          </div>
          {latest.data && latest.data.items.length === 0 && <p className="muted">No incidents.</p>}
          <ul className="incident-list">
            {latest.data?.items.map((i) => (
              <li key={i.id}>
                <Link to={`/incidents/${i.id}`}>
                  <span className="mono">#{i.id}</span> {categoryLabel(i.category)} · {i.camera_name}
                </Link>
                <span className="row-meta">
                  {i.is_simulated && <SimulatedBadge />} <StateBadge state={i.state} />
                  <span className="muted small">score {fmtScore(i.model_score)} · {fmtTime(i.first_seen_at)}</span>
                </span>
              </li>
            ))}
          </ul>
        </section>
        <section className="card">
          <h2>Live activity</h2>
          {recent.length === 0 && <p className="muted">Waiting for events…</p>}
          <ul className="event-feed">
            {recent.slice(0, 15).map((e, idx) => (
              <li key={`${e.at}-${idx}`}>
                <span className="mono small">{new Date(e.at).toLocaleTimeString()}</span> <strong>{e.type}</strong>{" "}
                <span className="muted small">{describeEvent(e.data)}</span>
              </li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}

function describeEvent(d: Record<string, unknown>): string {
  if ("camera_name" in d) return `${String(d.camera_name)} · ${String(d.category)} · ${String(d.state)}${d.is_simulated ? " · SIMULATED" : ""}`;
  if ("camera_id" in d) return `camera ${String(d.camera_id)} → ${String(d.status)}`;
  return "";
}
