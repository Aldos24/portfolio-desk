"""Fernet encrypt/decrypt for user API keys.

The Fernet key comes only from Settings.fernet_key (FERNET_KEY in .env).
Losing FERNET_KEY makes stored keys unreadable: users must /connect again.
"""
from __future__ import annotations

from cryptography.fernet import Fernet, InvalidToken


class CryptoError(Exception):
    """Base error for key encryption."""


class CryptoNotConfigured(CryptoError):
    """FERNET_KEY is missing or malformed."""


class DecryptionError(CryptoError):
    """Ciphertext is corrupted or was encrypted with another FERNET_KEY."""


class Crypto:
    def __init__(self, fernet_key: str | None) -> None:
        if not fernet_key:
            raise CryptoNotConfigured("FERNET_KEY is not set")
        try:
            self._fernet = Fernet(fernet_key.encode() if isinstance(fernet_key, str) else fernet_key)
        except (ValueError, TypeError) as exc:
            raise CryptoNotConfigured("FERNET_KEY is malformed (expected 32-byte urlsafe base64)") from exc

    @classmethod
    def from_settings(cls, settings) -> "Crypto":
        key = settings.fernet_key.get_secret_value() if settings.fernet_key else None
        return cls(key)

    def encrypt(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")

    def decrypt(self, token: str) -> str:
        try:
            return self._fernet.decrypt(token.encode("ascii")).decode("utf-8")
        except (InvalidToken, ValueError) as exc:
            raise DecryptionError("cannot decrypt: wrong FERNET_KEY or corrupted data") from exc


def generate_key() -> str:
    return Fernet.generate_key().decode("ascii")
