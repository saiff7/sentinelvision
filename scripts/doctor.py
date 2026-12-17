#!/usr/bin/env python3
"""SentinelVision environment doctor: reports what is actually installed and working.

Run with the app environment for full checks:
    backend/.venv/bin/python scripts/doctor.py
It also runs (with fewer checks) under any Python 3.10+.
Exit code 1 if a required check fails. Nothing is installed or modified (except that the
data directory is created if missing, to test writability).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
results: list[tuple[str, str, str]] = []  # (status, check, detail)


def add(status: str, check: str, detail: str = "") -> None:
    results.append((status, check, detail))


def run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False).stdout.strip()  # noqa: S603
    except (OSError, subprocess.TimeoutExpired):
        return None


def main() -> int:
    os.environ.setdefault("SV_CONFIG_FILE", str(ROOT / "configs" / "default.yaml"))
    add("info", "platform", f"{platform.platform()} ({platform.machine()})")
    v = sys.version_info
    in_app_env = Path(sys.prefix).resolve() == (ROOT / "backend" / ".venv").resolve()
    add(
        "ok" if (v.major, v.minor) == (3, 12) else "warn",
        "python",
        f"{sys.version.split()[0]} at {sys.executable}"
        + ("" if in_app_env else " (not the app env: run backend/.venv/bin/python scripts/doctor.py)"),
    )

    for tool, required in (("uv", True), ("node", True), ("npm", True), ("docker", False), ("ffmpeg", False)):
        path = shutil.which(tool)
        ver = run([tool, "--version"]) if path else None
        add(
            "ok" if path else ("fail" if required else "info"),
            tool,
            (ver.splitlines()[0] if ver else "") if path else "not found" + ("" if required else " (optional)"),
        )
    if shutil.which("docker"):
        daemon = run(["docker", "info", "--format", "{{.OperatingSystem}} {{.Architecture}}"])
        add("ok" if daemon else "warn", "docker daemon", daemon or "not running (start Docker Desktop for Docker mode)")

    try:
        import cv2

        reg = cv2.videoio_registry
        streams = [reg.getBackendName(b) for b in reg.getStreamBackends() if reg.hasBackend(b)]
        add("ok" if "FFMPEG" in streams else "fail", "opencv", f"{cv2.__version__}; stream backends: {streams}")
    except ImportError:
        add("fail" if in_app_env else "info", "opencv", "not importable in this interpreter")

    try:
        import onnxruntime as ort

        provs = ort.get_available_providers()
        add("ok", "onnxruntime", f"{ort.__version__}; providers: {provs}")
        if platform.system() == "Darwin":
            add(
                "ok" if "CoreMLExecutionProvider" in provs else "warn",
                "coreml provider",
                "available (actual op coverage is model-specific; see benchmark --profile)"
                if "CoreMLExecutionProvider" in provs
                else "not available",
            )
    except ImportError:
        add("fail" if in_app_env else "info", "onnxruntime", "not importable in this interpreter")

    if in_app_env:
        from sentinelvision.config import get_settings
        from sentinelvision.vision.backends.onnx_runtime import ONNXRuntimeDetector

        s = get_settings()
        try:
            s.ensure_dirs()
            probe = s.data_dir / ".doctor"
            probe.write_text("ok")
            probe.unlink()
            add("ok", "data dir", str(s.data_dir.resolve()))
        except OSError as exc:
            add("fail", "data dir", f"{s.data_dir}: {exc}")
        add(
            "info",
            "detector mode",
            s.detector.value + (" (DEMO - simulated detections)" if s.detector.value == "mock" else ""),
        )
        det = ONNXRuntimeDetector(s.model_manifest, prefer_coreml=s.prefer_coreml)
        det.load()
        h = det.health()
        add(
            "ok" if h.state.value == "ready" else "warn",
            "model",
            f"{h.state.value}: {h.message}"
            + (f"; active providers {h.active_providers}" if h.active_providers else ""),
        )
        media = sorted(p.name for p in s.resolved_media_dir.glob("*.mp4"))
        add("info", "media files", ", ".join(media) or "none (scripts/setup.sh --fixture creates a synthetic one)")

    train_py = ROOT / "model" / ".venv-train" / "bin" / "python"
    if train_py.exists():
        out = run(
            [
                str(train_py),
                "-c",
                "import torch,json;print(json.dumps({'torch':torch.__version__,"
                "'mps':torch.backends.mps.is_available()}))",
            ]
        )
        add("ok" if out else "warn", "training env", out or "present but torch import failed")
    else:
        add("info", "training env", "not created (scripts/setup.sh --with-training)")

    width = max(len(c) for _, c, _ in results)
    sym = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL", "info": "INFO"}
    for st, check, detail in results:
        print(f"[{sym[st]}] {check.ljust(width)}  {detail}")
    if "--json" in sys.argv:
        print(json.dumps([{"status": s, "check": c, "detail": d} for s, c, d in results], indent=2))
    return 1 if any(s == "fail" for s, _, _ in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
