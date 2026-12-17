# Security

## Threat model (local deployment)
Assets: camera credentials, evidence stills, incident records, accounts. Adversaries: other users
on the LAN, a malicious web page in an operator's browser (CSRF), a stolen database copy, log
readers. Out of scope: an attacker with root on the host.

## Controls
| Area | Control | Where |
|---|---|---|
| Passwords | Argon2id (argon2-cffi defaults), min 12 chars, rehash on login | `auth/passwords.py` |
| Sessions | 256-bit random token, HttpOnly + SameSite=Strict cookie on `/api`, SHA-256 at rest, absolute TTL (12 h) + idle timeout (60 min), revoked on password/role change | `auth/sessions.py` |
| Brute force | per-account lockout (5 failures → 15 min), per-IP limit (20/min), generic errors, dummy hash for unknown users | `api/routes/auth.py` |
| Authorization | server-side role → permission matrix on every route (admin / operator / viewer) | `auth/roles.py`, `api/deps.py` |
| CSRF | unsafe methods require `X-Requested-With: sentinelvision`; no CORS is configured | `api/deps.py` |
| Camera credentials | Fernet-encrypted at rest; key from `SV_ENCRYPTION_KEY` or `data/secret.key` (0600); never returned; redacted from logs and errors | `auth/crypto.py`, `logging_config.py` |
| Secrets in settings | SMTP password / webhook secret write-only, encrypted, excluded from audit details | `services/settings_service.py` |
| Evidence | served only to authenticated users, `no-store`, path confinement, SHA-256 integrity check, access audited | `api/routes/incidents.py`, `storage/evidence.py` |
| File sources | confined to the media directory, extension allow-list | `camera/sources/file_source.py` |
| Webhooks | HMAC-SHA256 over `"{timestamp}.{body}"`, no redirects followed, no media in payload | `alerts/webhook_channel.py` |
| HTTP headers | CSP, X-Frame-Options DENY, nosniff, no-referrer, Permissions-Policy | `main.py`, `deploy/nginx.conf` |
| Containers | non-root, read-only rootfs, `cap_drop: ALL`, no-new-privileges, localhost-only port | `deploy/` |
| Audit | logins, failures, user/camera/settings changes, reviews, evidence views, alerts | `services/audit.py` |

## Operator checklist
- Keep the default localhost binding, or terminate TLS in a reverse proxy and set `SV_COOKIE_SECURE=true`.
- Back up `data/secret.key` together with the database; without it stored credentials cannot be decrypted.
- Give most users the `viewer` or `operator` role; keep admins few.
- Restrict webhook destinations to systems you control (admins can configure any http(s) URL).

## Tested
`backend/tests/security/` covers unauthenticated access to every protected route, forged cookies,
headers, CORS, secret non-disclosure, default-off notifications, privilege escalation, missing-model
reporting; integration tests cover CSRF, lockout and credential redaction.
