import type { ReactNode } from "react";

export function StatCard(props: { label: string; value: ReactNode; tone?: "ok" | "warn" | "danger" | "muted"; hint?: string }) {
  return (
    <div className={`stat-card tone-${props.tone ?? "muted"}`}>
      <div className="stat-label">{props.label}</div>
      <div className="stat-value">{props.value}</div>
      {props.hint && <div className="stat-hint">{props.hint}</div>}
    </div>
  );
}
