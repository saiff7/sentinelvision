"""Password hashing with Argon2id (argon2-cffi defaults, RFC 9106 low-memory profile)."""

from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

_ph = PasswordHasher()

MIN_PASSWORD_LENGTH = 12


class WeakPasswordError(ValueError):
    pass


def validate_password_strength(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise WeakPasswordError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if password.strip() != password:
        raise WeakPasswordError("Password must not start or end with whitespace.")
    if len(set(password)) < 5:
        raise WeakPasswordError("Password is too repetitive.")


def hash_password(password: str) -> str:
    return _ph.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _ph.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


# Used to equalise timing when the username does not exist.
DUMMY_HASH = _ph.hash("sentinelvision-dummy-password")


def needs_rehash(password_hash: str) -> bool:
    return _ph.check_needs_rehash(password_hash)
