import { describe, expect, it } from "vitest";
import { ApiError, api, request } from "../api/client";
import { mockFetch } from "./helpers";

describe("api client", () => {
  it("sends the CSRF header and JSON body", async () => {
    const calls = mockFetch({ "POST /api/auth/login": { id: 1 } });
    await api.login("a", "b");
    expect(calls[0].headers["X-Requested-With"]).toBe("sentinelvision");
    expect(calls[0].headers["Content-Type"]).toBe("application/json");
    expect(calls[0].body).toEqual({ username: "a", password: "b" });
  });

  it("raises ApiError with server detail", async () => {
    mockFetch({ "GET /api/x": () => ({ status: 409, body: { detail: "Cannot verify" } }) });
    await expect(request("GET", "/api/x")).rejects.toMatchObject({ status: 409, message: "Cannot verify" });
  });

  it("flattens validation error lists", async () => {
    mockFetch({ "GET /api/x": () => ({ status: 422, body: { detail: [{ msg: "bad a" }, { msg: "bad b" }] } }) });
    const err = await request("GET", "/api/x").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).message).toBe("bad a; bad b");
  });

  it("handles 204", async () => {
    mockFetch({ "DELETE /api/cameras/3": () => ({ status: 204 }) });
    await expect(api.deleteCamera(3)).resolves.toBeUndefined();
  });

  it("builds incident filters", async () => {
    const calls = mockFetch({ "GET /api/incidents": { total: 0, items: [] } });
    await api.incidents({ state: ["NEW", "VERIFIED"], simulated: false, limit: 10 });
    expect(calls[0].url).toBe("/api/incidents?state=NEW&state=VERIFIED&simulated=false&limit=10&offset=0");
  });
});
