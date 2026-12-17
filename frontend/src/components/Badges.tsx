import type { IncidentState } from "../types/api";

const STATE_CLASS: Record<IncidentState, string> = {
  NEW: "badge badge-danger",
  ACKNOWLEDGED: "badge badge-warn",
  VERIFIED: "badge badge-danger-solid",
  FALSE_POSITIVE: "badge badge-muted",
  ESCALATED: "badge badge-purple",
  CLOSED: "badge badge-muted",
};

const STATE_LABEL: Record<IncidentState, string> = {
  NEW: "New – needs review",
  ACKNOWLEDGED: "Acknowledged",
  VERIFIED: "Verified",
  FALSE_POSITIVE: "False positive",
  ESCALATED: "Escalated",
  CLOSED: "Closed",
};

export function StateBadge({ state }: { state: IncidentState }) {
  return <span className={STATE_CLASS[state]}>{STATE_LABEL[state]}</span>;
}

const CAM_CLASS: Record<string, string> = {
  online: "badge badge-ok",
  connecting: "badge badge-warn",
  reconnecting: "badge badge-warn",
  completed: "badge badge-muted",
  stopped: "badge badge-muted",
  error: "badge badge-danger",
};

export function CameraStatusBadge({ status }: { status: string }) {
  return <span className={CAM_CLASS[status] ?? "badge badge-muted"}>{status}</span>;
}

export function SimulatedBadge() {
  return (
    <span className="badge badge-demo" title="Created by the DEMO mock detector. Not a real detection.">
      SIMULATED
    </span>
  );
}
