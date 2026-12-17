# Camera integration

Only connect cameras you are authorized to monitor.

## Common behaviour

- Each camera runs one worker thread. Duplicate workers are prevented.
- `sample_fps` controls how many frames per second are sent to the detector (default 2).
- The per-camera queue holds at most `SV_FRAME_QUEUE_SIZE` frames (default 2); when inference is
  slower than sampling, the **oldest** frame is dropped and counted.
- Live sources reconnect with exponential backoff (`SV_RECONNECT_INITIAL_S` → `SV_RECONNECT_MAX_S`,
  ±20% jitter). Statuses: connecting, online, reconnecting, completed (file ended), stopped, error.
- **Test** (UI or `POST /api/cameras/{id}/test`) opens the source, reads one frame, and reports
  resolution, FPS, backend and elapsed time, with a 15 s hard timeout.

## Local video files (verified)

Files must be inside the media directory (`SV_MEDIA_DIR`, default `data/media`). Paths are
resolved and confined to that directory (no `..`, absolute paths or symlink escapes). Allowed:
`.mp4 .mov .mkv .avi .m4v .webm`. Files play in real time; enable **Loop file** to repeat.

```bash
cp /path/to/authorized_clip.mp4 data/media/
```

Then add a camera: type *Local video file*, choose the file. A synthetic test video can be
generated with `backend/.venv/bin/sentinelvision generate-fixture` (it is not real footage).

## RTSP (implemented; not yet tested against a physical camera)

- URL: `rtsp://host:554/path` or `rtsps://…`. Credentials may be entered in separate fields or
  embedded in the URL; either way they are stripped from the stored URI, encrypted with Fernet,
  injected only in memory when opening, and never logged or returned.
- Transport: `SV_RTSP_TRANSPORT=tcp` (default) or `udp`, set via OpenCV's
  `OPENCV_FFMPEG_CAPTURE_OPTIONS`.
- Timeouts: `SV_RTSP_OPEN_TIMEOUT_MS`, `SV_RTSP_READ_TIMEOUT_MS` (default 10 s each).
- Uses the FFmpeg bundled in the OpenCV wheel; no system ffmpeg is required.

Bulk import without putting passwords in files:

```bash
cp configs/cameras.example.yaml configs/cameras.yaml   # git-ignored; edit it
export SV_CAM_FRONT_USER=... SV_CAM_FRONT_PASS=...
backend/.venv/bin/sentinelvision import-cameras configs/cameras.yaml
```

Manufacturer stream paths differ; consult your camera's documentation. Compatibility with specific
models is **not** claimed.

## USB / built-in cameras (implemented; not exercised in tests)

Enter the device index (e.g. `0`). On macOS this uses AVFoundation and the process running
SentinelVision needs Camera permission (System Settings → Privacy & Security → Camera). Not
available in Docker as shipped.

## ONVIF (not implemented)

Planned as a discovery adapter that produces RTSP sources; no ONVIF code exists yet.
