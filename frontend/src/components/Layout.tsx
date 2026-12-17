import { NavLink, Outlet } from "react-router-dom";
import { useAuth } from "../hooks/useAuth";
import { useEventStream } from "../hooks/useEventStream";
import { useAsync } from "../hooks/useAsync";
import { api } from "../api/client";
import { DemoBanner } from "./DemoBanner";

export function Layout() {
  const { user, logout, can } = useAuth();
  const { connected } = useEventStream();
  const health = useAsync(() => api.health(), [], 15000);
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark" aria-hidden>◎</span> SentinelVision
        </div>
        <nav>
          <NavLink to="/" end>Dashboard</NavLink>
          <NavLink to="/incidents">Incidents</NavLink>
          <NavLink to="/cameras">Cameras</NavLink>
          <NavLink to="/system">System health</NavLink>
          {can("manage_settings") && <NavLink to="/settings">Settings</NavLink>}
        </nav>
        <div className="sidebar-foot">
          <div className={connected ? "live live-on" : "live"} title="Server-Sent Events connection">
            {connected ? "● Live updates" : "○ Live updates offline"}
          </div>
          <div className="whoami">
            {user?.username} <span className="role">{user?.role}</span>
          </div>
          <button className="btn btn-ghost" onClick={() => void logout()}>
            Sign out
          </button>
        </div>
      </aside>
      <main className="content">
        {health.data?.demo_mode && <DemoBanner />}
        {health.data?.status === "degraded" && (
          <div className="error-box">System degraded: database {health.data.database}, scheduler {health.data.scheduler}.</div>
        )}
        <Outlet />
      </main>
    </div>
  );
}
