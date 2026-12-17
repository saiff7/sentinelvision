"""Write evaluation reports as JSON and Markdown."""

from __future__ import annotations

import json
import math
from pathlib import Path

DISCLAIMER = (
    "These metrics describe this model on this evaluation data only. They are not a guarantee of "
    "real-world performance. All alerts require human review."
)


def _f(v) -> str:
    if isinstance(v, float):
        return "n/a" if math.isnan(v) else f"{v:.3f}"
    return str(v)


def write_report(report: dict, out_dir: Path, stem: str = "evaluation") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / f"{stem}.json"
    jp.write_text(json.dumps(report, indent=2, default=lambda o: None if isinstance(o, float) and math.isnan(o) else o))
    lines = [f"# SentinelVision evaluation report: {report.get('model', '?')}", "", f"> {DISCLAIMER}", ""]
    for k in ("model", "validation_status", "dataset", "split", "created_at"):
        if k in report:
            lines.append(f"- **{k}**: {report[k]}")
    fr = report.get("frame_metrics")
    if fr:
        lines += [
            "",
            "## Frame-level detection",
            "",
            f"mAP50 **{_f(fr['mAP50'])}**, mAP50-95 **{_f(fr['mAP50_95'])}** over {fr['images']} images "
            f"(operating threshold {fr['score_threshold']}).",
            "",
            "| class | GT | AP50 | AP50-95 | precision | recall | F1 |",
            "|---|---|---|---|---|---|---|",
        ]
        for c, v in fr["per_class"].items():
            lines.append(
                f"| {c} | {v['gt_instances']} | {_f(v['AP50'])} | {_f(v['AP50_95'])} | "
                f"{_f(v['precision'])} | {_f(v['recall'])} | {_f(v['f1'])} |"
            )
    for cond, m in (report.get("by_condition") or {}).items():
        lines += ["", f"### Condition: {cond}", "", "| value | images | mAP50 | mAP50-95 |", "|---|---|---|---|"]
        for val, mm in m.items():
            lines.append(f"| {val} | {mm['images']} | {_f(mm['mAP50'])} | {_f(mm['mAP50_95'])} |")
    ev = report.get("event_metrics")
    if ev:
        lines += [
            "",
            "## Event level",
            "",
            "| video | GT events | incidents | event recall | event precision | false alerts / camera-hour |",
            "|---|---|---|---|---|---|",
        ]
        for vid, m in ev.items():
            lines.append(
                f"| {vid} | {m['gt_events']} | {m['pred_incidents']} | {_f(m['event_recall'])} | "
                f"{_f(m['event_precision'])} | {_f(m['false_alerts_per_camera_hour'])} |"
            )
    mp = out_dir / f"{stem}.md"
    mp.write_text("\n".join(lines) + "\n")
    return jp, mp
