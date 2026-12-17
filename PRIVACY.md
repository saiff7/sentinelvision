# Privacy

SentinelVision processes video **locally**. It has no cloud component, no telemetry and no paid
API. Details and operator guidance: [docs/privacy.md](docs/privacy.md).

What it stores (in `SV_DATA_DIR`): user accounts (username, Argon2id hash, role), encrypted camera
credentials, incident metadata (camera, time, category, model score, review state), **one JPEG
still per incident** (configurable, retention-limited, default 30 days), and an audit log
(including the source IP of logged actions).

What it never does: facial recognition, identity or demographic inference, tracking a person
across frames or cameras, intent inference, recording continuous video, sending images in
notifications, or contacting emergency services.

Operators are responsible for lawful basis, signage, retention choices, access control and data
subject requests under the laws that apply to their cameras.
