from datetime import timedelta

import pytest

from sentinelvision.auth.crypto import SecretBox
from sentinelvision.auth.passwords import (
    WeakPasswordError,
    hash_password,
    validate_password_strength,
    verify_password,
)
from sentinelvision.auth.roles import Permission, has_permission


def test_password_hash_roundtrip():
    h = hash_password("a-long-enough-password")
    assert h.startswith("$argon2id$")
    assert verify_password(h, "a-long-enough-password")
    assert not verify_password(h, "wrong-password-here")
    assert not verify_password("not-a-hash", "x")


@pytest.mark.parametrize("pw", ["short", "aaaaaaaaaaaaaaaa", " leading-space-pass"])
def test_weak_passwords(pw):
    with pytest.raises(WeakPasswordError):
        validate_password_strength(pw)


def test_secret_box_creates_private_key_file(tmp_path):
    kf = tmp_path / "k" / "secret.key"
    box = SecretBox.from_settings(None, kf)
    assert oct(kf.stat().st_mode & 0o777) == "0o600"
    tok = box.encrypt("camera-pass")
    assert tok and "camera-pass" not in tok
    assert SecretBox.from_settings(None, kf).decrypt(tok) == "camera-pass"
    assert box.encrypt(None) is None and box.encrypt("") is None
    other = SecretBox.from_settings(None, tmp_path / "other.key")
    with pytest.raises(ValueError):
        other.decrypt(tok)


def test_role_matrix():
    assert has_permission("admin", Permission.MANAGE_USERS)
    assert has_permission("operator", Permission.REVIEW)
    assert not has_permission("operator", Permission.MANAGE_CAMERAS)
    assert not has_permission("viewer", Permission.REVIEW)
    assert has_permission("viewer", Permission.VIEW)
    assert not has_permission("nobody", Permission.VIEW)


def test_session_expiry(tmp_path):
    from sentinelvision.auth.sessions import create_session, resolve_session
    from sentinelvision.db.models import User, utcnow
    from sentinelvision.db.session import Database, run_migrations

    url = f"sqlite:///{tmp_path / 'db.sqlite'}"
    run_migrations(url)
    db = Database(url)
    with db.session() as s:
        u = User(username="u1", password_hash=hash_password("a-long-enough-password"), role="viewer")
        s.add(u)
        s.flush()
        tok = create_session(s, u, ttl_hours=1)
    with db.session() as s:
        assert resolve_session(s, tok, idle_minutes=30) is not None
        assert resolve_session(s, tok, idle_minutes=30, now=utcnow() + timedelta(minutes=31)) is None
    with db.session() as s:
        assert resolve_session(s, tok, idle_minutes=30) is None  # expired session was deleted
        assert resolve_session(s, "garbage", idle_minutes=30) is None
        assert resolve_session(s, None, idle_minutes=30) is None
