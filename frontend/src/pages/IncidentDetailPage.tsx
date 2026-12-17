import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import { useAsync } from "../hooks/useAsync";
import { useLiveRefresh } from "../hooks/useEventStream";
import { useAuth } from "../hooks/useAuth";
import { SimulatedBadge, StateBadge } from "../components/Badges";
import { ErrorBox } from "../components/ErrorBox";
import { EvidenceViewer } from "../components/EvidenceViewer";
import { categoryLabel, fmtScore, fmtTime } from "../components/format";
import type { IncidentState, ReviewAction } from "../types/api";

/** Mirrors the server's transition table (the server remains the authority). */
export const ALLOWED: Record<IncidentState, ReviewAction[]> = {
  NEW: ["acknowledge", "verify", "dismiss", "escalate", "close"],
  ACKNOWLEDGED: ["verify", "dismiss", "escalate", "close"],
  VERIFIED: ["escalate", "close"],
  FALSE_POSITIVE: ["close"],
  ESCALATED: ["close"],
  CLOSED: [],
};

const LABEL: Record<ReviewAction, string> = {
  acknowledge: "Acknowledge",
  verify: "Verify (confirmed by reviewer)",
  dismiss: "Dismiss as false positive",
  escalate: "Escalate",
  close: "Close",
};

export function IncidentDetailPage() {
  const id = Number(useParams().id);
  const { can } = useAuth();
  const inc = useAsync(() => api.incident(id), [id]);
  useLiveRefresh(["incident."], () => inc.reload());
  const [note, setNote] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function review(action: ReviewAction) {
    setBusy(true);
    setError(null);
    try {
      await api.review(id, action, note.trim() || undefined);
      setNote("");
      inc.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const i = inc.data;
  return (
    <div className="page">
      <p><Link to="/incidents">← Incidents</Link></p>
      <ErrorBox error={inc.error} />
      {i && (
        <>
          <div className="page-head">
            <h1>Incident #{i.id}</h1>
            <StateBadge state={i.state} />
            {i.is_simulated && <SimulatedBadge />}
          </div>
          {i.is_simulated && (
            <div className="demo-banner" data-testid="simulated-notice">
              <strong>SIMULATED INCIDENT</strong> — created by the DEMO mock detector from a synthetic marker. Not a real detection.
            </div>
          )}
          <div className="two-col">
            <section className="card">
              <h2>Evidence snapshot</h2>
              <EvidenceViewer incident={i} />
            </section>
            <section className="card">
              <h2>Details</h2>
              <dl className="kv">
                <dt>Camera</dt><dd>{i.camera_id ? <Link to={`/cameras/${i.camera_id}`}>{i.camera_name}</Link> : i.camera_name}</dd>
                <dt>First seen</dt><dd>{fmtTime(i.first_seen_at)}</dd>
                <dt>Last seen</dt><dd>{fmtTime(i.last_seen_at)}</dd>
                <dt>Detection category</dt><dd>{categoryLabel(i.category)}</dd>
                <dt>Model score</dt><dd className="mono">{fmtScore(i.model_score)} <span className="muted small">(model output, not a probability of danger)</span></dd>
                <dt>Trigger</dt><dd>{i.trigger === "temporal" ? "Repeated observations" : "Single high-score frame"}</dd>
                <dt>Observations</dt><dd>{i.observation_count}</dd>
                <dt>Model version</dt><dd className="mono small">{i.model_version}</dd>
                <dt>Inference backend</dt><dd className="mono small">{i.inference_backend}</dd>
                <dt>Review state</dt><dd>{i.state}{i.reviewed_by ? ` (by ${i.reviewed_by})` : ""}</dd>
                {i.review_note && (<><dt>Last note</dt><dd>{i.review_note}</dd></>)}
              </dl>
              {can("review") ? (
                ALLOWED[i.state].length > 0 && (
                  <div className="review">
                    <label>
                      Review note (optional)
                      <textarea value={note} onChange={(e) => setNote(e.target.value)} maxLength={2000} rows={2} />
                    </label>
                    <div className="review-actions">
                      {ALLOWED[i.state].map((a) => (
                        <button key={a} className={`btn ${a === "dismiss" || a === "close" ? "" : "btn-primary"}`} disabled={busy} onClick={() => void review(a)}>
                          {LABEL[a]}
                        </button>
                      ))}
                    </div>
                    <p className="muted small">Escalation notifies configured channels only. SentinelVision never contacts emergency services.</p>
                  </div>
                )
              ) : (
                <p className="muted small">Your role can view but not review incidents.</p>
              )}
              <ErrorBox error={error} />
            </section>
          </div>
          <section className="card">
            <h2>Audit history</h2>
            <ol className="timeline">
              {i.audit?.map((a) => (
                <li key={a.id}>
                  <span className="mono small">{fmtTime(a.timestamp)}</span> <strong>{a.action}</strong> by {a.actor}
                  {a.details && "note" in a.details && a.details.note ? <div className="muted small">“{String(a.details.note)}”</div> : null}
                </li>
              ))}
            </ol>
          </section>
        </>
      )}
    </div>
  );
}
