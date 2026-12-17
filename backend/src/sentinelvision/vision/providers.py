"""ONNX Runtime execution-provider discovery and selection.

Only reports what ONNX Runtime itself says. Registering the CoreML provider does not
prove that any given operator ran on the GPU or Neural Engine; use
``model/training/benchmark.py --profile`` to see per-node provider assignment.
"""

from __future__ import annotations

import platform

COREML = "CoreMLExecutionProvider"
CPU = "CPUExecutionProvider"


def available_providers() -> list[str]:
    try:
        import onnxruntime as ort
    except ImportError:  # pragma: no cover
        return []
    return list(ort.get_available_providers())


def coreml_provider_options(cache_dir: str | None = None) -> dict[str, str]:
    opts = {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}
    if cache_dir:
        opts["ModelCacheDirectory"] = cache_dir
    return opts


def select_providers(prefer_coreml: bool, cache_dir: str | None = None) -> list:
    """Return the provider list to request: CoreML first when available and preferred, CPU always."""
    avail = available_providers()
    chosen: list = []
    if prefer_coreml and COREML in avail and platform.system() == "Darwin":
        chosen.append((COREML, coreml_provider_options(cache_dir)))
    chosen.append(CPU)
    return chosen


def provider_names(providers: list) -> list[str]:
    return [p[0] if isinstance(p, tuple) else p for p in providers]


def runtime_info() -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "available_providers": available_providers(),
    }
    try:
        import onnxruntime as ort

        info["onnxruntime_version"] = ort.__version__
        info["onnxruntime_device"] = ort.get_device()
    except ImportError:  # pragma: no cover
        info["onnxruntime_version"] = None
    try:
        import cv2

        info["opencv_version"] = cv2.__version__
        info["opencv_stream_backends"] = [
            cv2.videoio_registry.getBackendName(b)
            for b in cv2.videoio_registry.getStreamBackends()
            if cv2.videoio_registry.hasBackend(b)
        ]
    except ImportError:  # pragma: no cover
        info["opencv_version"] = None
    return info
