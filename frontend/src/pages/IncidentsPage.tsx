import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { useAsync } from "../hooks/useAsync";
import { useLiveRefresh } from "../hooks/useEventStream";
import { SimulatedBadge, StateBadge } from "../components/Badges";
import { ErrorBox } from "../components/ErrorBox";
import { categoryLabel, fmtScore, fmtTime } from "../components/format";
import type { IncidentState } from "../types/api";

const STATES: IncidentState[] = ["NEW", "ACKNOWLEDGED", "VERIFIED", "ESCALATED", "FALSE_POSITIVE", "CLOSED"];
const PAGE = 25;

export function IncidentsPage() {
  const [state, setState] = useState<string>("");
  const [sim, setSim] = useState<string>("");
  const [offset, setOffset] = useState(0);
  const list = useAsync(
    () => api.incidents({ state: state ? [state] : undefined, simulated: sim === "" ? undefined : sim === "true", limit: PAGE, offset }),
    [state, sim, offset],
  );
  useLiveRefresh(["incident."], () => list.reload());

  return (
    <div className="page">
      <h1>Incidents</h1>
      <p className="muted">Every incident is a possible detection that requires human review. Scores are model outputs, not probabilities of danger.</p>
      <div className="filters">
        <label>
          State
          <select value={state} onChange={(e) => { setState(e.target.value); setOffset(0); }}>
            <option value="">All</option>
            {STATES.map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </label>
        <label>
          Source
          <select value={sim} onChange={(e) => { setSim(e.target.value); setOffset(0); }}>
            <option value="">All</option>
            <option value="false">Real detector only</option>
            <option value="true">Simulated (demo) only</option>
          </select>
        </label>
      </div>
      <ErrorBox error={list.error} />
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>First seen</th>
              <th>Camera</th>
              <th>Category</th>
              <th>Model score</th>
              <th>Observations</th>
              <th>Review state</th>
            </tr>
          </thead>
          <tbody>
            {list.data?.items.length === 0 && (
              <tr><td colSpan={7} className="muted">No incidents match.</td></tr>
            )}
            {list.data?.items.map((i) => (
              <tr key={i.id} className={i.is_simulated ? "row-sim" : undefined}>
                <td><Link to={`/incidents/${i.id}`}>#{i.id}</Link></td>
                <td>{fmtTime(i.first_seen_at)}</td>
                <td>{i.camera_name}</td>
                <td>{categoryLabel(i.category)} {i.is_simulated && <SimulatedBadge />}</td>
                <td className="mono">{fmtScore(i.model_score)}</td>
                <td>{i.observation_count}</td>
                <td><StateBadge state={i.state} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {list.data && list.data.total > PAGE && (
        <div className="pager">
          <button className="btn btn-small" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
          <span className="muted small">{offset + 1}–{Math.min(offset + PAGE, list.data.total)} of {list.data.total}</span>
          <button className="btn btn-small" disabled={offset + PAGE >= list.data.total} onClick={() => setOffset(offset + PAGE)}>Next</button>
        </div>
      )}
    </div>
  );
}
