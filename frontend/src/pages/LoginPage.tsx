import { useState, type FormEvent } from "react";
import { useAuth } from "../hooks/useAuth";
import { ErrorBox } from "../components/ErrorBox";

export function LoginPage() {
  const { login, setup, needsSetup } = useAuth();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (needsSetup && password !== confirm) {
      setError("Passwords do not match");
      return;
    }
    setBusy(true);
    try {
      if (needsSetup) await setup(username, password);
      else await login(username, password);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login-wrap">
      <form className="card login-card" onSubmit={submit} aria-label={needsSetup ? "Create administrator" : "Sign in"}>
        <div className="brand brand-lg">
          <span className="brand-mark" aria-hidden>◎</span> SentinelVision
        </div>
        <h1>{needsSetup ? "Create the first administrator" : "Sign in"}</h1>
        {needsSetup && (
          <p className="muted">No accounts exist yet. This one-time step creates an administrator account.</p>
        )}
        <label>
          Username
          <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" required />
        </label>
        <label>
          Password
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            autoComplete={needsSetup ? "new-password" : "current-password"}
            required
          />
        </label>
        {needsSetup && (
          <label>
            Confirm password
            <input type="password" value={confirm} onChange={(e) => setConfirm(e.target.value)} autoComplete="new-password" required />
          </label>
        )}
        {needsSetup && <p className="muted small">At least 12 characters.</p>}
        <ErrorBox error={error} />
        <button className="btn btn-primary" type="submit" disabled={busy}>
          {needsSetup ? "Create administrator" : "Sign in"}
        </button>
        <p className="muted small">
          Alerts are possible detections that require human review. Authorized use only.
        </p>
      </form>
    </div>
  );
}
