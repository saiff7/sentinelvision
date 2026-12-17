import { render } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import type { ReactElement } from "react";
import { vi } from "vitest";
import { AuthProvider } from "../hooks/useAuth";
import type { Incident, User } from "../types/api";

export type Handler = (init: RequestInit | undefined, url: string) => { status?: number; body?: unknown };
export interface Call {
  method: string;
  url: string;
  body: unknown;
  headers: Record<string, string>;
}

/** Route-table fetch mock. Keys are "METHOD /path" (path without query string). */
export function mockFetch(routes: Record<string, Handler | object>): Call[] {
  const calls: Call[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      const path = url.split("?")[0];
      calls.push({
        method,
        url,
        body: init?.body ? JSON.parse(String(init.body)) : undefined,
        headers: (init?.headers ?? {}) as Record<string, string>,
      });
      const h = routes[`${method} ${path}`];
      if (h === undefined) return new Response(JSON.stringify({ detail: "not mocked" }), { status: 404 });
      const r = typeof h === "function" ? (h as Handler)(init, url) : { body: h };
      const status = r.status ?? 200;
      return new Response(status === 204 ? null : JSON.stringify(r.body ?? {}), { status });
    }),
  );
  return calls;
}

export const user = (role: User["role"], perms: string[]): User => ({
  id: 1,
  username: `${role}1`,
  role,
  is_active: true,
  permissions: perms,
  created_at: "2026-01-01T00:00:00Z",
  last_login_at: null,
});

export const ADMIN = user("admin", ["view", "review", "operate_cameras", "manage_cameras", "manage_settings", "manage_users", "view_audit"]);
export const OPERATOR = user("operator", ["view", "review", "operate_cameras"]);
export const VIEWER = user("viewer", ["view"]);

export function incident(over: Partial<Incident> = {}): Incident {
  return {
    id: 7,
    camera_id: 1,
    camera_name: "Lobby",
    category: "handgun",
    state: "NEW",
    model_score: 0.91,
    trigger: "temporal",
    observation_count: 4,
    first_seen_at: "2026-01-01T10:00:00Z",
    last_seen_at: "2026-01-01T10:00:05Z",
    model_name: "rtdetrv2-sv",
    model_version: "rtdetrv2-sv:1.0.0",
    inference_backend: "onnxruntime/CPUExecutionProvider",
    is_simulated: false,
    has_evidence: true,
    evidence_purged: false,
    evidence_bbox: { x1: 10, y1: 10, x2: 50, y2: 40 },
    evidence_version: "abc123",
    frame_width: 640,
    frame_height: 360,
    review_note: null,
    reviewed_by: null,
    created_at: "2026-01-01T10:00:00Z",
    updated_at: "2026-01-01T10:00:00Z",
    audit: [{ id: 1, timestamp: "2026-01-01T10:00:00Z", actor: "system", action: "incident.created", target_type: "incident", target_id: "7", details: null }],
    ...over,
  };
}

export function renderAt(path: string, routePath: string, element: ReactElement) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <AuthProvider>
        <Routes>
          <Route path={routePath} element={element} />
        </Routes>
      </AuthProvider>
    </MemoryRouter>,
  );
}
