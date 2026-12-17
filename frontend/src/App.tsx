import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AuthProvider, useAuth } from "./hooks/useAuth";
import { EventStreamProvider } from "./hooks/useEventStream";
import { Layout } from "./components/Layout";
import { LoginPage } from "./pages/LoginPage";
import { DashboardPage } from "./pages/DashboardPage";
import { CamerasPage } from "./pages/CamerasPage";
import { CameraMonitorPage } from "./pages/CameraMonitorPage";
import { IncidentsPage } from "./pages/IncidentsPage";
import { IncidentDetailPage } from "./pages/IncidentDetailPage";
import { SettingsPage } from "./pages/SettingsPage";
import { SystemPage } from "./pages/SystemPage";

export function AppRoutes() {
  const { user, loading, can } = useAuth();
  if (loading) return <div className="login-wrap muted">Loading…</div>;
  if (!user) return <LoginPage />;
  return (
    <EventStreamProvider enabled>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<DashboardPage />} />
          <Route path="incidents" element={<IncidentsPage />} />
          <Route path="incidents/:id" element={<IncidentDetailPage />} />
          <Route path="cameras" element={<CamerasPage />} />
          <Route path="cameras/:id" element={<CameraMonitorPage />} />
          <Route path="system" element={<SystemPage />} />
          {can("manage_settings") && <Route path="settings" element={<SettingsPage />} />}
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </EventStreamProvider>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </BrowserRouter>
  );
}
