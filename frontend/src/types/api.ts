export type Role = "admin" | "operator" | "viewer";

export interface User {
  id: number;
  username: string;
  role: Role;
  is_active: boolean;
  permissions: string[];
  created_at: string;
  last_login_at: string | null;
}

export type IncidentState = "NEW" | "ACKNOWLEDGED" | "VERIFIED" | "FALSE_POSITIVE" | "ESCALATED" | "CLOSED";
export type ReviewAction = "acknowledge" | "verify" | "dismiss" | "escalate" | "close";

export interface BBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score?: number;
}

export interface AuditEntry {
  id: number;
  timestamp: string;
  actor: string;
  action: string;
  target_type: string | null;
  target_id: string | null;
  details: Record<string, unknown> | null;
}

export interface Incident {
  id: number;
  camera_id: number | null;
  camera_name: string;
  category: string;
  state: IncidentState;
  model_score: number;
  trigger: string;
  observation_count: number;
  first_seen_at: string;
  last_seen_at: string;
  model_name: string;
  model_version: string;
  inference_backend: string;
  is_simulated: boolean;
  has_evidence: boolean;
  evidence_purged: boolean;
  evidence_bbox: BBox | null;
  /** Changes whenever the stored evidence image is replaced. */
  evidence_version: string | null;
  frame_width: number | null;
  frame_height: number | null;
  review_note: string | null;
  reviewed_by: string | null;
  created_at: string;
  updated_at: string;
  audit?: AuditEntry[];
}

export interface IncidentList {
  total: number;
  items: Incident[];
}

export interface IncidentSummary {
  by_state: Record<IncidentState, number>;
  unreviewed: number;
  total: number;
  simulated_total: number;
}

export type SourceType = "file" | "rtsp" | "usb";

export interface CameraRuntime {
  status: string;
  error: string | null;
  frames_read?: number;
  frames_sampled?: number;
  frames_dropped?: number;
  queue_depth?: number;
  queue_high_water?: number;
  reconnects?: number;
  last_reconnect_s?: number | null;
  measured_read_fps?: number | null;
  last_frame_at?: string | null;
  resolution?: string | null;
  source_fps?: number | null;
  backend?: string | null;
}

export interface Camera {
  id: number;
  name: string;
  location: string | null;
  source_type: SourceType;
  uri: string;
  has_credentials: boolean;
  enabled: boolean;
  sample_fps: number;
  loop_file: boolean;
  status: string;
  last_error: string | null;
  last_seen_at: string | null;
  runtime: CameraRuntime;
  created_at: string;
}

export interface CameraTestResult {
  ok: boolean;
  message: string;
  width: number | null;
  height: number | null;
  fps: number | null;
  backend: string | null;
  elapsed_ms: number | null;
}

export interface Health {
  status: "ok" | "degraded";
  version: string;
  database: string;
  scheduler: string;
  demo_mode: boolean;
}

export interface DetectorHealth {
  state: "not_loaded" | "ready" | "unavailable" | "error" | "closed";
  detector_type: string;
  model_name: string | null;
  model_version: string | null;
  is_simulated: boolean;
  requested_providers: string[];
  active_providers: string[];
  available_providers: string[];
  classes: string[];
  validation_status: string | null;
  message: string | null;
}

export interface SchedulerStats {
  running: boolean;
  frames_processed: number;
  frames_skipped_no_model: number;
  errors: number;
  latency_ms_p50: number | null;
  latency_ms_p95: number | null;
  latency_samples: number;
  inference_fps_10s: number | null;
  queue_backlog: number;
  frames_dropped_total: number;
  per_camera_processed: Record<string, number>;
}

export interface SystemStatus {
  version: string;
  demo_mode: boolean;
  detector: DetectorHealth | null;
  runtime: Record<string, unknown>;
  scheduler: SchedulerStats | null;
  event_engine: Record<string, number>;
  cameras: { total: number; enabled: number; online: number; offline: number };
  alerts: { sent: number; failed: number };
  sse_subscribers: number;
  storage: { evidence_free_bytes: number; evidence_total_bytes: number };
  users: number;
}

export interface RuntimeSettings {
  detection: {
    min_score: number;
    confirm_observations: number;
    confirm_window_s: number;
    high_score_single_frame: number;
    event_timeout_s: number;
  };
  privacy: {
    store_evidence: boolean;
    evidence_retention_days: number;
    keep_reviewed_positive_evidence: boolean;
    snapshot_max_width: number;
  };
  alerts: {
    in_app: boolean;
    notify_on: string[];
    include_simulated: boolean;
    email: {
      enabled: boolean;
      smtp_host: string;
      smtp_port: number;
      security: "starttls" | "ssl" | "none";
      username: string;
      from_addr: string;
      to_addrs: string[];
      has_password: boolean;
    };
    webhook: { enabled: boolean; url: string; timeout_s: number; has_secret: boolean };
  };
}

export interface LiveEvent {
  type: string;
  at: string;
  data: Record<string, unknown>;
}
