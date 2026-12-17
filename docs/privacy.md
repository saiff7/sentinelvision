# Privacy guide for operators

## Data minimisation built in
- No continuous recording: only the detector receives frames; one still per incident is stored.
- Stills are retention-limited (default 30 days, `Settings → Privacy`); incident metadata remains.
  Verified/escalated incidents keep evidence by default (configurable).
- Snapshots are downscaled to `snapshot_max_width` (default 1920 px).
- Storing evidence can be disabled entirely.
- Notifications contain no images and no direct image URLs.
- No face detection/recognition, identity, demographic or behaviour inference, no cross-camera tracking.
- Everything stays on the host; no telemetry, no cloud.

## Your responsibilities
- Lawful basis and purpose limitation for the cameras you connect; required signage.
- A documented review procedure: a human must verify every alert before acting.
- Access control: grant the minimum role; review the audit log.
- Retention: choose the shortest period that meets your obligations.
- Data subject requests: incident stills can be located by camera and time in the Incidents page.
- Do not use footage for model training without a documented right to do so.

## Where data lives
`SV_DATA_DIR` (default `data/`, Docker volume `sv-data`): `sentinelvision.db`, `evidence/YYYY/MM/DD/*.jpg`,
`secret.key`. Deleting the directory/volume removes everything.
