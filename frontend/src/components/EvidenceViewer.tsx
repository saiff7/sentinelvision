import { useState } from "react";
import type { Incident } from "../types/api";
import { api } from "../api/client";

/** Evidence still with the detector's bounding box drawn as an overlay (the stored image is unmodified). */
export function EvidenceViewer({ incident }: { incident: Incident }) {
  if (!incident.has_evidence) {
    return (
      <div className="evidence-empty">
        {incident.evidence_purged ? "Evidence deleted by the retention policy." : "No evidence image stored."}
      </div>
    );
  }
  // The server replaces the image (and its box) when a better frame arrives. Keying on the version
  // remounts the <img>, so a new box is never drawn over the previous, still-displayed image.
  return <EvidenceImage key={incident.evidence_version ?? "none"} incident={incident} />;
}

function EvidenceImage({ incident }: { incident: Incident }) {
  const [failed, setFailed] = useState(false);
  const [loaded, setLoaded] = useState(false);
  if (failed) return <div className="evidence-empty">Evidence image could not be loaded.</div>;
  const b = incident.evidence_bbox;
  const w = incident.frame_width ?? 0;
  const h = incident.frame_height ?? 0;
  return (
    <div className="evidence">
      <img
        src={api.evidenceUrl(incident.id, incident.evidence_version)}
        alt={`Evidence for incident ${incident.id}`}
        onLoad={() => setLoaded(true)}
        onError={() => setFailed(true)}
      />
      {loaded && b && w > 0 && h > 0 && (
        <svg className="evidence-overlay" viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" aria-hidden>
          <rect x={b.x1} y={b.y1} width={b.x2 - b.x1} height={b.y2 - b.y1} />
        </svg>
      )}
    </div>
  );
}
