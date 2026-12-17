"""Command-line administration: ``sentinelvision <command>`` (or ``uv run sentinelvision``)."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

import yaml


def _settings():
    from sentinelvision.config import get_settings

    s = get_settings()
    s.ensure_dirs()
    return s


def cmd_migrate(_: argparse.Namespace) -> int:
    from sentinelvision.db.session import run_migrations

    s = _settings()
    run_migrations(s.resolved_database_url)
    print("Database migrated to head.")
    return 0


def cmd_create_user(a: argparse.Namespace) -> int:
    from sqlalchemy import select

    from sentinelvision.auth.passwords import WeakPasswordError, hash_password, validate_password_strength
    from sentinelvision.db.models import Role, User
    from sentinelvision.db.session import Database, run_migrations
    from sentinelvision.services.audit import audit

    s = _settings()
    run_migrations(s.resolved_database_url)
    pw = a.password_stdin and sys.stdin.readline().rstrip("\n") or None
    if pw is None:
        pw = getpass.getpass("Password: ")
        if getpass.getpass("Repeat: ") != pw:
            print("Passwords do not match", file=sys.stderr)
            return 2
    try:
        validate_password_strength(pw)
    except WeakPasswordError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    db = Database(s.resolved_database_url)
    with db.session() as sess:
        if sess.scalar(select(User).where(User.username == a.username)):
            print("User already exists", file=sys.stderr)
            return 1
        u = User(username=a.username, password_hash=hash_password(pw), role=Role(a.role).value)
        sess.add(u)
        sess.flush()
        audit(sess, "user.created_cli", "cli", "user", u.id, {"username": u.username, "role": u.role})
    print(f"Created {a.role} user '{a.username}'.")
    return 0


def cmd_generate_fixture(a: argparse.Namespace) -> int:
    from sentinelvision.devtools.fixture import generate_fixture

    s = _settings()
    out = Path(a.output) if a.output else s.resolved_media_dir / "synthetic_fixture.mp4"
    generate_fixture(out, seconds=a.seconds)
    print(f"Wrote SYNTHETIC test fixture (not real footage): {out}")
    return 0


def cmd_import_cameras(a: argparse.Namespace) -> int:
    """Import cameras from a YAML file (see configs/cameras.example.yaml)."""
    import os

    from sqlalchemy import select

    from sentinelvision.auth.crypto import SecretBox
    from sentinelvision.camera.sources.file_source import resolve_media_path
    from sentinelvision.camera.sources.rtsp_source import split_credentials
    from sentinelvision.db.models import Camera
    from sentinelvision.db.session import Database, run_migrations
    from sentinelvision.services.audit import audit

    s = _settings()
    run_migrations(s.resolved_database_url)
    box = SecretBox.from_settings(s.encryption_key, s.resolved_secret_key_file)
    data = yaml.safe_load(Path(a.file).read_text()) or {}
    db = Database(s.resolved_database_url)
    n = 0
    with db.session() as sess:
        for c in data.get("cameras", []):
            st = c["source_type"]
            uri, user, pw = c["uri"], None, None
            if st == "rtsp":
                uri, user, pw = split_credentials(uri)
                user = os.environ.get(c["username_env"]) if c.get("username_env") else user
                pw = os.environ.get(c["password_env"]) if c.get("password_env") else pw
            elif st == "file":
                resolve_media_path(s.resolved_media_dir, uri)
            if sess.scalar(select(Camera).where(Camera.name == c["name"])):
                print(f"skip existing camera {c['name']}")
                continue
            cam = Camera(
                name=c["name"],
                location=c.get("location"),
                source_type=st,
                uri=uri,
                username_enc=box.encrypt(user),
                password_enc=box.encrypt(pw),
                enabled=c.get("enabled", True),
                sample_fps=float(c.get("sample_fps", 2.0)),
                loop_file=bool(c.get("loop_file", False)),
            )
            sess.add(cam)
            sess.flush()
            audit(sess, "camera.created_cli", "cli", "camera", cam.id, {"name": cam.name, "source_type": st})
            n += 1
    print(f"Imported {n} camera(s).")
    return 0


def cmd_providers(_: argparse.Namespace) -> int:
    from sentinelvision.vision.providers import runtime_info

    print(json.dumps(runtime_info(), indent=2))
    return 0


def cmd_check_model(a: argparse.Namespace) -> int:
    from sentinelvision.vision.backends.onnx_runtime import ONNXRuntimeDetector

    det = ONNXRuntimeDetector(Path(a.manifest), prefer_coreml=not a.cpu)
    det.load()
    print(json.dumps(det.health().to_dict(), indent=2))
    return 0 if det.ready else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sentinelvision")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("migrate", help="apply database migrations").set_defaults(fn=cmd_migrate)
    cu = sub.add_parser("create-user", help="provision a user account")
    cu.add_argument("username")
    cu.add_argument("--role", choices=["admin", "operator", "viewer"], default="viewer")
    cu.add_argument("--password-stdin", action="store_true", help="read the password from stdin")
    cu.set_defaults(fn=cmd_create_user)
    gf = sub.add_parser("generate-fixture", help="write a SYNTHETIC test video into the media directory")
    gf.add_argument("--output")
    gf.add_argument("--seconds", type=float, default=12.0)
    gf.set_defaults(fn=cmd_generate_fixture)
    ic = sub.add_parser("import-cameras", help="import cameras from YAML")
    ic.add_argument("file")
    ic.set_defaults(fn=cmd_import_cameras)
    sub.add_parser("providers", help="show ONNX Runtime / OpenCV runtime info").set_defaults(fn=cmd_providers)
    cm = sub.add_parser("check-model", help="load and validate a model manifest")
    cm.add_argument("--manifest", default="model/manifest.yaml")
    cm.add_argument("--cpu", action="store_true", help="CPU provider only")
    cm.set_defaults(fn=cmd_check_model)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
