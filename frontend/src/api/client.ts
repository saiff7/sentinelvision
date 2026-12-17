/** Minimal typed API client. Cookies carry the session; a custom header blocks CSRF. */
import type {
  AuditEntry,
  Camera,
  CameraTestResult,
  Health,
  Incident,
  IncidentList,
  IncidentSummary,
  ReviewAction,
  Role,
  RuntimeSettings,
  SourceType,
  SystemStatus,
  User,
} from "../types/api";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

function detailToMessage(detail: unknown, fallback: string): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => (d && typeof d === "object" && "msg" in d ? String((d as { msg: unknown }).msg) : String(d)))
      .join("; ");
  }
  return fallback;
}

export async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { "X-Requested-With": "sentinelvision", Accept: "application/json" };
  const init: RequestInit = { method, headers, credentials: "same-origin" };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const res = await fetch(path, init);
  if (res.status === 204) return undefined as T;
  let data: unknown = null;
  const text = await res.text();
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  if (!res.ok) {
    const detail = data && typeof data === "object" && "detail" in data ? (data as { detail: unknown }).detail : null;
    throw new ApiError(res.status, detailToMessage(detail, `${res.status} ${res.statusText}`));
  }
  return data as T;
}

export interface CameraInput {
  name: string;
  location?: string | null;
  source_type: SourceType;
  uri: string;
  username?: string;
  password?: string;
  enabled?: boolean;
  sample_fps?: number;
  loop_file?: boolean;
}

export const api = {
  health: () => request<Health>("GET", "/api/health"),
  system: () => request<SystemStatus>("GET", "/api/system"),
  setupStatus: () => request<{ needs_setup: boolean }>("GET", "/api/auth/setup-status"),
  setup: (username: string, password: string) => request<User>("POST", "/api/auth/setup", { username, password }),
  login: (username: string, password: string) => request<User>("POST", "/api/auth/login", { username, password }),
  logout: () => request<{ ok: boolean }>("POST", "/api/auth/logout"),
  me: () => request<User>("GET", "/api/auth/me"),
  changePassword: (current_password: string, new_password: string) =>
    request<{ ok: boolean }>("POST", "/api/auth/password", { current_password, new_password }),

  users: () => request<User[]>("GET", "/api/users"),
  createUser: (username: string, password: string, role: Role) =>
    request<User>("POST", "/api/users", { username, password, role }),
  updateUser: (id: number, patch: { role?: Role; is_active?: boolean; password?: string }) =>
    request<User>("PUT", `/api/users/${id}`, patch),

  cameras: () => request<Camera[]>("GET", "/api/cameras"),
  camera: (id: number) => request<Camera>("GET", `/api/cameras/${id}`),
  media: () => request<{ files: string[] }>("GET", "/api/cameras/media"),
  createCamera: (c: CameraInput) => request<Camera>("POST", "/api/cameras", c),
  updateCamera: (id: number, c: Partial<CameraInput>) => request<Camera>("PUT", `/api/cameras/${id}`, c),
  deleteCamera: (id: number) => request<void>("DELETE", `/api/cameras/${id}`),
  testCamera: (id: number) => request<CameraTestResult>("POST", `/api/cameras/${id}/test`),
  startCamera: (id: number) => request<Camera>("POST", `/api/cameras/${id}/start`),
  stopCamera: (id: number) => request<Camera>("POST", `/api/cameras/${id}/stop`),
  snapshotUrl: (id: number, bust: number) => `/api/cameras/${id}/snapshot?t=${bust}`,

  incidents: (params: { state?: string[]; camera_id?: number; simulated?: boolean; limit?: number; offset?: number }) => {
    const q = new URLSearchParams();
    params.state?.forEach((s) => q.append("state", s));
    if (params.camera_id !== undefined) q.set("camera_id", String(params.camera_id));
    if (params.simulated !== undefined) q.set("simulated", String(params.simulated));
    q.set("limit", String(params.limit ?? 50));
    q.set("offset", String(params.offset ?? 0));
    return request<IncidentList>("GET", `/api/incidents?${q.toString()}`);
  },
  incidentSummary: () => request<IncidentSummary>("GET", "/api/incidents/summary"),
  incident: (id: number) => request<Incident>("GET", `/api/incidents/${id}`),
  review: (id: number, action: ReviewAction, note?: string) =>
    request<Incident>("POST", `/api/incidents/${id}/${action}`, note ? { note } : {}),
  evidenceUrl: (id: number, version?: string | null) =>
    `/api/incidents/${id}/evidence${version ? `?v=${encodeURIComponent(version)}` : ""}`,
  verifyEvidence: (id: number) =>
    request<{ present: boolean; intact: boolean; sha256?: string }>("GET", `/api/incidents/${id}/evidence/verify`),

  settings: () => request<RuntimeSettings>("GET", "/api/settings"),
  updateSettings: (patch: Record<string, unknown>) => request<RuntimeSettings>("PUT", "/api/settings", patch),
  testNotification: () =>
    request<{ results: { channel: string; ok: boolean; error: string | null }[]; message?: string }>(
      "POST",
      "/api/settings/test-notification",
    ),
  audit: (limit = 100) => request<AuditEntry[]>("GET", `/api/audit?limit=${limit}`),
};
