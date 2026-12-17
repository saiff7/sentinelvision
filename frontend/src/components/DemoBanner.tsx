export function DemoBanner() {
  return (
    <div className="demo-banner" role="alert" data-testid="demo-banner">
      <strong>DEMO MODE</strong> — the mock detector is active. Detections are <strong>simulated</strong> from a
      synthetic test marker. This is not AI and does not detect firearms.
    </div>
  );
}
