import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AuthProvider } from "../hooks/useAuth";
import { AppRoutes } from "../App";
import { ADMIN, mockFetch } from "./helpers";

function renderApp() {
  return render(
    <MemoryRouter>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </MemoryRouter>,
  );
}

const base = {
  "GET /api/health": { status: "ok", version: "0.1.0", database: "ok", scheduler: "running", demo_mode: false },
  "GET /api/system": {
    version: "0.1.0",
    demo_mode: false,
    detector: null,
    runtime: {},
    scheduler: null,
    event_engine: { active_events: 0 },
    cameras: { total: 0, enabled: 0, online: 0, offline: 0 },
    alerts: { sent: 0, failed: 0 },
    sse_subscribers: 0,
    storage: { evidence_free_bytes: 0, evidence_total_bytes: 0 },
    users: 1,
  },
  "GET /api/incidents/summary": { by_state: {}, unreviewed: 0, total: 0, simulated_total: 0 },
  "GET /api/incidents": { total: 0, items: [] },
};

describe("login", () => {
  it("shows sign-in and logs in", async () => {
    let authed = false;
    const calls = mockFetch({
      ...base,
      "GET /api/auth/me": () => (authed ? { body: ADMIN } : { status: 401, body: { detail: "Not authenticated" } }),
      "GET /api/auth/setup-status": { needs_setup: false },
      "POST /api/auth/login": () => {
        authed = true;
        return { body: ADMIN };
      },
    });
    renderApp();
    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Username"), "admin");
    await userEvent.type(screen.getByLabelText("Password"), "correct-horse-battery-1");
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("heading", { name: "Dashboard" })).toBeInTheDocument();
    expect(calls.find((c) => c.url === "/api/auth/login")?.body).toEqual({ username: "admin", password: "correct-horse-battery-1" });
  });

  it("shows server error on bad credentials", async () => {
    mockFetch({
      "GET /api/auth/me": () => ({ status: 401, body: { detail: "Not authenticated" } }),
      "GET /api/auth/setup-status": { needs_setup: false },
      "POST /api/auth/login": () => ({ status: 401, body: { detail: "Invalid username or password" } }),
    });
    renderApp();
    await userEvent.type(await screen.findByLabelText("Username"), "admin");
    await userEvent.type(screen.getByLabelText("Password"), "nope");
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Invalid username or password");
  });

  it("offers first-run administrator setup when no users exist", async () => {
    const calls = mockFetch({
      ...base,
      "GET /api/auth/me": () => ({ status: 401, body: { detail: "Not authenticated" } }),
      "GET /api/auth/setup-status": { needs_setup: true },
      "POST /api/auth/setup": { ...ADMIN },
    });
    renderApp();
    expect(await screen.findByRole("heading", { name: "Create the first administrator" })).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Username"), "admin");
    await userEvent.type(screen.getByLabelText("Password"), "correct-horse-battery-1");
    await userEvent.type(screen.getByLabelText("Confirm password"), "mismatch-password-xx");
    await userEvent.click(screen.getByRole("button", { name: "Create administrator" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Passwords do not match");
    expect(calls.some((c) => c.url === "/api/auth/setup")).toBe(false);
    await userEvent.clear(screen.getByLabelText("Confirm password"));
    await userEvent.type(screen.getByLabelText("Confirm password"), "correct-horse-battery-1");
    await userEvent.click(screen.getByRole("button", { name: "Create administrator" }));
    await waitFor(() => expect(calls.some((c) => c.url === "/api/auth/setup")).toBe(true));
  });
});
