# Troubleshooting

Start with `backend/.venv/bin/python scripts/doctor.py`.

| Symptom | Cause / fix |
|---|---|
| Dashboard says model `unavailable` | No weights at the manifest path (default `model/weights/model.onnx`). Train/export a model and set `SV_MODEL_MANIFEST`, or use `SV_DETECTOR=mock` for the DEMO. This is intentional - nothing is faked. |
| Model `error: ... checksum mismatch` | Weights changed after export; re-export or update `weights.sha256` deliberately. |
| Model `error: Input ... not in model inputs` | Manifest `input.name` / size / output format does not match the ONNX graph. |
| CoreML session takes ~11 s on first start | CoreML compiles the model. Measured: 10.9 s cold, 2.1 s on the next start using the cache in `data/coreml_cache/`. |
| CoreML not used | Only on macOS with the CoreML EP present (`doctor.py`). Docker is always CPU. |
| File camera: "must be inside the configured media directory" | Copy the video into `SV_MEDIA_DIR` (default `data/media`) and use its relative path. |
| RTSP camera stays `reconnecting` | Check URL path for your camera model, credentials, network reachability; try `SV_RTSP_TRANSPORT=udp`; use **Test** to see the sanitised error. |
| USB camera fails on macOS | Grant Camera permission to the terminal/app running the backend. |
| `401` errors in the browser console before login | Expected: the app probes `/api/auth/me`. |
| `403 Missing CSRF header` from scripts | Send `X-Requested-With: sentinelvision` on POST/PUT/DELETE. |
| Account locked | Wait `SV_LOGIN_LOCKOUT_MINUTES` or have an admin reset the password. |
| Lost `data/secret.key` | Stored camera/SMTP/webhook secrets cannot be decrypted; re-enter them. |
| Live updates show "offline" | Reverse proxies must not buffer `/api/events/stream` (see `deploy/nginx.conf`). |
| Docker: `docker info` fails | Start Docker Desktop. |
| Frontend `npm ci` engine warnings | Node ≥ 24 required; jsdom is pinned to 29.1.1 for Node 24.8 compatibility. |
| Training: `RTDetrHungarianMatcher requires the scipy library` | Use the training env from `scripts/setup.sh --with-training` (scipy is pinned there). |
