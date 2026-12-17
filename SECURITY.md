# Security policy

## Reporting a vulnerability

Please report suspected vulnerabilities privately to the maintainers (use the repository's private
security-advisory feature if hosted on a forge that supports it). Do not open public issues for
security problems. Include steps to reproduce, affected version/commit and impact.

## Scope

In scope: the backend API, authentication/session handling, camera-credential storage, evidence
access control, notification channels, Docker deployment files and the frontend.

## Supported versions

Only the latest commit on the default branch is supported during 0.x development.

## Security model (summary)

See [docs/security.md](docs/security.md) for details: Argon2id passwords, server-side sessions in
HttpOnly SameSite=Strict cookies, server-side role checks on every protected route, CSRF header,
Fernet-encrypted camera credentials and notification secrets, credential redaction in logs and
errors, protected evidence with integrity hashes, append-only audit log, hardened containers.

## Hard rules for contributors

- Never commit secrets, camera credentials, keys, databases, footage or model weights.
- Never log or return camera credentials; use `redact()` for any message that may contain a URL.
- Every new route must declare a permission via `require(Permission.X)`.
