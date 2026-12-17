"""Symmetric encryption for stored secrets (camera credentials, SMTP password, webhook secret).

Uses Fernet (AES-128-CBC + HMAC-SHA256) from the ``cryptography`` package. The key comes
from ``SV_ENCRYPTION_KEY`` or a key file created with 0600 permissions on first start.
Losing the key makes stored credentials unrecoverable (re-enter them).
"""

from __future__ import annotations

import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


class SecretBox:
    def __init__(self, key: bytes):
        self._f = Fernet(key)

    @classmethod
    def from_settings(cls, encryption_key: str | None, key_file: Path) -> SecretBox:
        if encryption_key:
            return cls(encryption_key.encode())
        if key_file.exists():
            return cls(key_file.read_bytes().strip())
        key_file.parent.mkdir(parents=True, exist_ok=True)
        key = Fernet.generate_key()
        fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(key)
        return cls(key)

    def encrypt(self, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        return self._f.encrypt(value.encode()).decode()

    def decrypt(self, token: str | None) -> str | None:
        if not token:
            return None
        try:
            return self._f.decrypt(token.encode()).decode()
        except InvalidToken as exc:
            raise ValueError("Stored secret cannot be decrypted with the current key.") from exc
