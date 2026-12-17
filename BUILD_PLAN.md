# BUILD_PLAN

Plan derived from the master instructions and the verified environment audit (see BUILD_STATUS.md).

| Phase | Scope | Exit criteria |
|---|---|---|
| 0 | Read-only audit (repo empty; uv, Homebrew Python 3.12, Node 24.8, Docker present; no ffmpeg); decisions | ENGINEERING_DECISIONS.md written |
| 1 | uv-managed backend project with pinned deps; npm frontend; separate training env | `uv sync`, `npm ci` succeed |
| 2 | FastAPI app factory, SQLAlchemy models, Alembic migration, auth, roles, audit | auth/role/migration tests pass |
| 3 | Camera source interface; file source; bounded queue; worker with backoff; manager | worker/source tests pass on a generated fixture |
| 4 | Detector interface; DEMO MockDetector; Unavailable detector; factory | mock flagged simulated in API/UI |
| 5 | Temporal event engine; incident sink; evidence store; review transitions | dedup + review tests pass |
| 6 | React dashboard (8 pages), SSE client, demo indicators | Vitest + build + browser walkthrough |
| 7 | ONNX Runtime detector, manifest validation, CoreML provider selection, profiling | stub-model tests; real-architecture load + benchmark |
| 8 | RTSP source with credential isolation, timeouts, reconnection | credential/failure tests |
| 9 | Email + signed webhooks, retention purge, evidence integrity | channel tests |
| 10 | COCO/CVAT dataset tools, session split, licence manifest, RT-DETRv2 training, ONNX export | smoke run end to end |
| 11 | Frame and event-level metrics, condition slices, reports | metric tests vs hand-computed values |
| 12 | Dockerfiles, Compose, security review, documentation | `scripts/test.sh --docker` passes; stack verified |

Deliberately deferred: ONVIF discovery, SAHI tiling, model training on real data (requires
authorized, licensed data and a human decision), production TLS termination.
