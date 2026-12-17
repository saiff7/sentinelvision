import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { IncidentDetailPage } from "../pages/IncidentDetailPage";
import { OPERATOR, VIEWER, incident, mockFetch, renderAt } from "./helpers";

describe("incident review workflow", () => {
  it("operator acknowledges with a note, then sees next allowed actions", async () => {
    let current = incident();
    const calls = mockFetch({
      "GET /api/auth/me": OPERATOR,
      "GET /api/incidents/7": () => ({ body: current }),
      "POST /api/incidents/7/acknowledge": () => {
        current = incident({ state: "ACKNOWLEDGED", reviewed_by: "operator1" });
        return { body: current };
      },
    });
    renderAt("/incidents/7", "/incidents/:id", <IncidentDetailPage />);
    expect(await screen.findByRole("heading", { name: "Incident #7" })).toBeInTheDocument();
    expect(screen.getByText("New – needs review")).toBeInTheDocument();
    expect(screen.getByAltText("Evidence for incident 7")).toHaveAttribute("src", "/api/incidents/7/evidence?v=abc123");
    expect(screen.queryByTestId("simulated-notice")).toBeNull();
    await userEvent.type(screen.getByLabelText("Review note (optional)"), "checking camera");
    await userEvent.click(screen.getByRole("button", { name: "Acknowledge" }));
    await waitFor(() => expect(screen.getByText("Acknowledged")).toBeInTheDocument());
    const post = calls.find((c) => c.method === "POST")!;
    expect(post.url).toBe("/api/incidents/7/acknowledge");
    expect(post.body).toEqual({ note: "checking camera" });
    expect(screen.queryByRole("button", { name: "Acknowledge" })).toBeNull();
    expect(screen.getByRole("button", { name: "Verify (confirmed by reviewer)" })).toBeInTheDocument();
  });

  it("shows conflict errors from the server", async () => {
    mockFetch({
      "GET /api/auth/me": OPERATOR,
      "GET /api/incidents/7": incident(),
      "POST /api/incidents/7/verify": () => ({ status: 409, body: { detail: "Cannot verify an incident in state CLOSED" } }),
    });
    renderAt("/incidents/7", "/incidents/:id", <IncidentDetailPage />);
    await userEvent.click(await screen.findByRole("button", { name: "Verify (confirmed by reviewer)" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Cannot verify");
  });

  it("viewer cannot review", async () => {
    mockFetch({ "GET /api/auth/me": VIEWER, "GET /api/incidents/7": incident() });
    renderAt("/incidents/7", "/incidents/:id", <IncidentDetailPage />);
    expect(await screen.findByText("Your role can view but not review incidents.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Acknowledge" })).toBeNull();
  });

  it("closed incidents offer no actions; simulated incidents are labelled", async () => {
    mockFetch({
      "GET /api/auth/me": OPERATOR,
      "GET /api/incidents/7": incident({ state: "CLOSED", is_simulated: true, inference_backend: "mock-demo" }),
    });
    renderAt("/incidents/7", "/incidents/:id", <IncidentDetailPage />);
    expect(await screen.findByTestId("simulated-notice")).toHaveTextContent("Not a real detection");
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("purged evidence is explained", async () => {
    mockFetch({
      "GET /api/auth/me": OPERATOR,
      "GET /api/incidents/7": incident({ has_evidence: false, evidence_purged: true }),
    });
    renderAt("/incidents/7", "/incidents/:id", <IncidentDetailPage />);
    expect(await screen.findByText("Evidence deleted by the retention policy.")).toBeInTheDocument();
  });
});
