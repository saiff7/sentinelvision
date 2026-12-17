import { render, screen, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AuthProvider } from "../hooks/useAuth";
import { Layout } from "../components/Layout";
import { IncidentsPage } from "../pages/IncidentsPage";
import { ADMIN, incident, mockFetch } from "./helpers";

function renderLayout() {
  return render(
    <MemoryRouter initialEntries={["/incidents"]}>
      <AuthProvider>
        <Routes>
          <Route element={<Layout />}>
            <Route path="/incidents" element={<IncidentsPage />} />
          </Route>
        </Routes>
      </AuthProvider>
    </MemoryRouter>,
  );
}

describe("demo-mode visibility", () => {
  it("shows the DEMO banner and SIMULATED badges in demo mode", async () => {
    mockFetch({
      "GET /api/auth/me": ADMIN,
      "GET /api/health": { status: "ok", version: "0.1.0", database: "ok", scheduler: "running", demo_mode: true },
      "GET /api/incidents": {
        total: 2,
        items: [incident({ id: 1, is_simulated: true, inference_backend: "mock-demo" }), incident({ id: 2 })],
      },
    });
    renderLayout();
    const banner = await screen.findByTestId("demo-banner");
    expect(banner).toHaveTextContent("DEMO MODE");
    expect(banner).toHaveTextContent("does not detect firearms");
    const rows = await screen.findAllByRole("row");
    const simRow = rows.find((r) => within(r).queryByText("#1"))!;
    const realRow = rows.find((r) => within(r).queryByText("#2"))!;
    expect(within(simRow).getByText("SIMULATED")).toBeInTheDocument();
    expect(within(realRow).queryByText("SIMULATED")).toBeNull();
  });

  it("hides the banner when not in demo mode", async () => {
    mockFetch({
      "GET /api/auth/me": ADMIN,
      "GET /api/health": { status: "ok", version: "0.1.0", database: "ok", scheduler: "running", demo_mode: false },
      "GET /api/incidents": { total: 0, items: [] },
    });
    renderLayout();
    expect(await screen.findByText("No incidents match.")).toBeInTheDocument();
    expect(screen.queryByTestId("demo-banner")).toBeNull();
  });
});
