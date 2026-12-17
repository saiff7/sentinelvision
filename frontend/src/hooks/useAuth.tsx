import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { api, ApiError } from "../api/client";
import type { User } from "../types/api";

interface AuthState {
  user: User | null;
  loading: boolean;
  needsSetup: boolean;
  login: (u: string, p: string) => Promise<void>;
  setup: (u: string, p: string) => Promise<void>;
  logout: () => Promise<void>;
  can: (permission: string) => boolean;
}

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);
  const [needsSetup, setNeedsSetup] = useState(false);

  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const me = await api.me();
        if (alive) setUser(me);
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) {
          try {
            const s = await api.setupStatus();
            if (alive) setNeedsSetup(s.needs_setup);
          } catch {
            /* backend unreachable: show login */
          }
        }
      } finally {
        if (alive) setLoading(false);
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  const login = useCallback(async (u: string, p: string) => {
    setUser(await api.login(u, p));
  }, []);
  const setup = useCallback(async (u: string, p: string) => {
    setUser(await api.setup(u, p));
    setNeedsSetup(false);
  }, []);
  const logout = useCallback(async () => {
    try {
      await api.logout();
    } finally {
      setUser(null);
    }
  }, []);
  const can = useCallback((perm: string) => !!user?.permissions.includes(perm), [user]);

  return (
    <AuthContext.Provider value={{ user, loading, needsSetup, login, setup, logout, can }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth outside AuthProvider");
  return ctx;
}
