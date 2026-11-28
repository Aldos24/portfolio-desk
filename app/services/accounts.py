"""User accounts: encrypted Alpaca keys per Telegram user.

Keys are validated against Alpaca (paper) BEFORE anything is stored.
Methods are blocking (DB + Alpaca HTTP): call them via asyncio.to_thread from handlers.
"""
from __future__ import annotations

import logging
from typing import Callable

from alpaca.trading.client import TradingClient

from app.adapters.alpaca_client import (
    AccountSummary,
    fetch_account_summary,
    make_trading_client,
)
from app.core.crypto import Crypto, DecryptionError

log = logging.getLogger(__name__)

ClientFactory = Callable[[str, str], TradingClient]


class NotConnected(Exception):
    """User has no stored Alpaca keys."""


class KeysUnreadable(NotConnected):
    """Stored keys can't be decrypted (FERNET_KEY changed): user must reconnect."""


class AccountService:
    def __init__(self, session_factory, crypto: Crypto | None,
                 client_factory: ClientFactory = make_trading_client,
                 summary_fetcher: Callable[[TradingClient], AccountSummary] = fetch_account_summary,
                 broker_factory: Callable[[str, str], object] | None = None,
                 ) -> None:
        self.session_factory = session_factory
        self.crypto = crypto
        self.client_factory = client_factory
        self.summary_fetcher = summary_fetcher
        if broker_factory is None:
            from app.adapters.alpaca_client import AlpacaBroker
            broker_factory = AlpacaBroker
        self.broker_factory = broker_factory

    @property
    def configured(self) -> bool:
        return self.crypto is not None

    def _require_crypto(self) -> Crypto:
        if self.crypto is None:
            from app.core.crypto import CryptoNotConfigured
            raise CryptoNotConfigured("FERNET_KEY is not set")
        return self.crypto

    def connect(self, tg_id: int, key_id: str, secret: str) -> AccountSummary:
        """Validate keys with Alpaca, then store them encrypted. Raises on any failure."""
        crypto = self._require_crypto()
        key_id, secret = key_id.strip(), secret.strip()
        client = self.client_factory(key_id, secret)   # format + live-key + paper guard
        summary = self.summary_fetcher(client)        # real auth check
        from app.db.models import User

        with self.session_factory() as s:
            user = s.get(User, tg_id)
            if user is None:
                user = User(tg_id=tg_id)
                s.add(user)
            user.alpaca_key_enc = crypto.encrypt(key_id)
            user.alpaca_secret_enc = crypto.encrypt(secret)
            s.commit()
        log.info("user %s connected Alpaca paper account", tg_id)
        return summary

    def disconnect(self, tg_id: int) -> bool:
        """Remove stored keys. Returns True if there was something to remove."""
        from app.db.models import User

        with self.session_factory() as s:
            user = s.get(User, tg_id)
            if user is None or user.alpaca_key_enc is None:
                return False
            user.alpaca_key_enc = None
            user.alpaca_secret_enc = None
            s.commit()
        log.info("user %s disconnected Alpaca", tg_id)
        return True

    def is_connected(self, tg_id: int) -> bool:
        from app.db.models import User

        with self.session_factory() as s:
            user = s.get(User, tg_id)
            return bool(user and user.alpaca_key_enc and user.alpaca_secret_enc)

    def connected_user_ids(self) -> list[int]:
        from sqlalchemy import select

        from app.db.models import User

        with self.session_factory() as s:
            return list(s.scalars(select(User.tg_id).where(
                User.alpaca_key_enc.is_not(None), User.alpaca_secret_enc.is_not(None))))

    def get_credentials(self, tg_id: int) -> tuple[str, str]:
        """Decrypted (key_id, secret). Never log the result."""
        crypto = self._require_crypto()
        from app.db.models import User

        with self.session_factory() as s:
            user = s.get(User, tg_id)
            if not (user and user.alpaca_key_enc and user.alpaca_secret_enc):
                raise NotConnected(f"user {tg_id} has no Alpaca keys")
            enc_key, enc_secret = user.alpaca_key_enc, user.alpaca_secret_enc
        try:
            key_id, secret = crypto.decrypt(enc_key), crypto.decrypt(enc_secret)
        except DecryptionError as exc:
            raise KeysUnreadable(f"user {tg_id}: stored keys can't be decrypted") from exc
        return key_id, secret

    def get_alpaca_client(self, tg_id: int) -> TradingClient:
        """Paper TradingClient for the user. Raises NotConnected / KeysUnreadable."""
        return self.client_factory(*self.get_credentials(tg_id))

    def get_broker(self, tg_id: int):
        """Paper AlpacaBroker (trading + market data) for the user."""
        return self.broker_factory(*self.get_credentials(tg_id))

    def account_summary(self, tg_id: int) -> AccountSummary:
        return self.summary_fetcher(self.get_alpaca_client(tg_id))
