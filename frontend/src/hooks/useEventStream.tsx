import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import type { LiveEvent } from "../types/api";

type Listener = (e: LiveEvent) => void;

interface StreamState {
  connected: boolean;
  recent: LiveEvent[];
  subscribe: (fn: Listener) => () => void;
}

const StreamContext = createContext<StreamState>({ connected: false, recent: [], subscribe: () => () => {} });

const EVENT_TYPES = ["incident.created", "incident.updated", "camera.status", "alert.result"];

/** One EventSource per tab; components subscribe to the shared stream. */
export function EventStreamProvider({ children, enabled }: { children: ReactNode; enabled: boolean }) {
  const [connected, setConnected] = useState(false);
  const [recent, setRecent] = useState<LiveEvent[]>([]);
  const listeners = useRef(new Set<Listener>());

  useEffect(() => {
    if (!enabled) return;
    const es = new EventSource("/api/events/stream");
    const handler = (ev: MessageEvent) => {
      try {
        const msg = JSON.parse(ev.data) as LiveEvent;
        setRecent((r) => [msg, ...r].slice(0, 50));
        listeners.current.forEach((fn) => fn(msg));
      } catch {
        /* ignore malformed */
      }
    };
    EVENT_TYPES.forEach((t) => es.addEventListener(t, handler as EventListener));
    es.addEventListener("hello", () => setConnected(true));
    es.onopen = () => setConnected(true);
    es.onerror = () => setConnected(false);
    return () => {
      EVENT_TYPES.forEach((t) => es.removeEventListener(t, handler as EventListener));
      es.close();
      setConnected(false);
    };
  }, [enabled]);

  const subscribe = useCallback((fn: Listener) => {
    listeners.current.add(fn);
    return () => {
      listeners.current.delete(fn);
    };
  }, []);

  return <StreamContext.Provider value={{ connected, recent, subscribe }}>{children}</StreamContext.Provider>;
}

export function useEventStream(): StreamState {
  return useContext(StreamContext);
}

/** Re-run ``fn`` whenever an event whose type starts with one of ``prefixes`` arrives. */
export function useLiveRefresh(prefixes: string[], fn: () => void) {
  const { subscribe } = useEventStream();
  const ref = useRef(fn);
  ref.current = fn;
  const key = prefixes.join("|");
  useEffect(() => {
    const ps = key.split("|");
    return subscribe((e) => {
      if (ps.some((p) => e.type.startsWith(p))) ref.current();
    });
  }, [subscribe, key]);
}
