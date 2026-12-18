# SentinelVision

Local-first CCTV video analytics that connects to **authorized** cameras and raises
**human-reviewable** alerts when a detector reports a visible firearm-shaped object
(`handgun`, `long_gun`).

**New here? Start with [SHOWCASE.md](SHOWCASE.md)**: a short, illustrated overview of what it does,
how it works, the results, and what's next.

> **Status: application complete and tested. A first trained model (`guns_v1`, RT-DETRv2-r18) exists
> locally and produces real detections, but it is UNVALIDATED for real-world use and NON-COMMERCIAL
> (trained partly on CC BY-NC 4.0 CCTV data).** On a held-out real CCTV camera it reached mAP50 0.418;
> see [FINAL_REPORT.md](FINAL_REPORT.md). Model weights and datasets are not in Git. Without a model the
> detector reports `unavailable` and never invents detections; a clearly labelled DEMO mode exists only
> to exercise the pipeline. See [BUILD_STATUS.md](BUILD_STATUS.md) for what is implemented, tested and verified.

Every alert is a *possible* detection that requires human review. A model score is a model
output, not a probability that anyone is dangerous. SentinelVision does **not** do facial
recognition, identity or demographic inference, person tracking, intent inference, action
recognition, automatic accusations, or emergency-service dispatch.

## Screenshots

An incident raised by the trained model on a real CCTV camera it never saw during training. The box marks
the detected handgun, and a person decides what happens next.

![Incident detail: evidence snapshot with the detected handgun boxed, model score and review actions](docs/images/incident-detail.png)

| Dashboard | Incident list |
|---|---|
| ![Dashboard with camera status, unreviewed incidents and model state](docs/images/dashboard.png) | ![Incident list with category, model score and review state](docs/images/incidents.png) |

| Live camera monitor | System health |
|---|---|
| ![Live camera view with stream statistics](docs/images/camera-live.png) | ![System health: detector, scheduler, runtime and cameras](docs/images/system-health.png) |

Close-up of two real detections (handgun and long gun) on the held-out camera:

![Detection close-ups of a handgun and a long gun](docs/images/detection-examples.jpg)

<sub>CCTV frames: US Mock Attack dataset (Salazar-González et al., 2020), CC BY-NC 4.0. A staged exercise,
shown for non-commercial demonstration.</sub>

## What it does

- Camera sources: local video files, RTSP/RTSPS (OpenCV + bundled FFmpeg), USB/built-in cameras.
- One worker thread per camera with a bounded, drop-oldest frame queue and exponential-backoff reconnection.
- One shared inference scheduler and one detector instance for all cameras.
- Pluggable detectors: ONNX Runtime (CPU, plus CoreML on macOS when available), a DEMO mock, or none.
- Temporal event engine: groups repeated observations per camera/category, deduplicates, preserves
  a single high-score frame for review.
- Incidents with review workflow (NEW → ACKNOWLEDGED → VERIFIED / FALSE_POSITIVE → ESCALATED → CLOSED),
  evidence stills with SHA-256 integrity, retention purge, full audit trail.
- React dashboard with live Server-Sent Events, camera monitoring, incident review, settings, system health.
- Auth with Argon2id, server-side sessions, roles (admin / operator / viewer), CSRF protection,
  encrypted camera credentials. Email and signed webhook notifications (disabled by default).
- Dataset, training (RT-DETRv2 via Hugging Face Transformers, Apple MPS), ONNX export and evaluation tooling.
- Docker Compose CPU deployment.

## Quick start (native macOS / Linux)

Prerequisites: [uv](https://docs.astral.sh/uv/), Python 3.12 available to uv, Node.js ≥ 24. Nothing is installed globally.

```bash
scripts/setup.sh --fixture
```

```bash
backend/.venv/bin/python scripts/doctor.py
```

DEMO mode (simulated detections, clearly labelled everywhere):

```bash
SV_DETECTOR=mock scripts/start.sh dev
```

Open http://127.0.0.1:5173, create the first administrator, then add a camera of type
*Local video file* and pick `synthetic_fixture.mp4`.

With a real model (after training/exporting one, see [docs/model_training.md](docs/model_training.md)):

```bash
SV_MODEL_MANIFEST=model/weights/exp1/manifest.yaml scripts/start.sh dev
```

Docker (CPU only; CoreML is not available in Linux containers):

```bash
docker compose -f deploy/docker-compose.yml up -d --build
```

Then open http://127.0.0.1:8080.

## Tests

```bash
scripts/test.sh --docker
```

Runs Ruff, pytest (unit, integration, security, model tooling), frontend type-check + Vitest +
build, Compose validation and the Docker image builds.

## Documentation

| Topic | File |
|---|---|
| Architecture | [docs/architecture.md](docs/architecture.md) |
| Installation (native, Docker, future Linux edge) | [docs/installation.md](docs/installation.md) |
| Cameras (file, RTSP, USB) | [docs/camera_integration.md](docs/camera_integration.md) |
| Training a model | [docs/model_training.md](docs/model_training.md) |
| Evaluating a model, benchmarks | [docs/model_evaluation.md](docs/model_evaluation.md) |
| Security model | [docs/security.md](docs/security.md), [SECURITY.md](SECURITY.md) |
| Privacy | [docs/privacy.md](docs/privacy.md), [PRIVACY.md](PRIVACY.md) |
| Troubleshooting | [docs/troubleshooting.md](docs/troubleshooting.md) |
| Development | [docs/development.md](docs/development.md), [CONTRIBUTING.md](CONTRIBUTING.md) |
| Decisions and status | [ENGINEERING_DECISIONS.md](ENGINEERING_DECISIONS.md), [BUILD_STATUS.md](BUILD_STATUS.md) |
| Licences | [LICENSE](LICENSE), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md), [THIRD_PARTY_AUDIT.md](THIRD_PARTY_AUDIT.md) |

## Responsible use

Use only on cameras and footage you are authorized to process, follow local law on video
surveillance and signage, and keep a human in the loop for every decision. This software is not
production-ready for safety-critical use until a trained model has been independently evaluated
on representative, authorized data for your sites.

## License

Apache-2.0. See [LICENSE](LICENSE). Third-party components keep their own licences.
