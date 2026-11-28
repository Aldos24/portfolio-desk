"""Alpaca adapter. PAPER TRADING ONLY.

Live trading is refused unconditionally:
- clients are always built with paper=True and never with url_override;
- the resulting base URL is checked against the paper endpoint;
- live key IDs (prefix "AK") are rejected before any request.
All other code must obtain clients through this module.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

from alpaca.common.enums import BaseURL
from alpaca.common.exceptions import APIError
from alpaca.trading.client import TradingClient

PAPER_URL = BaseURL.TRADING_PAPER.value
LIVE_URL = BaseURL.TRADING_LIVE.value

KEY_ID_RE = re.compile(r"^[A-Z0-9]{16,40}$")
SECRET_RE = re.compile(r"^[A-Za-z0-9/+=_-]{30,80}$")


class AlpacaError(Exception):
    """Base error for the Alpaca adapter."""


class LiveTradingForbidden(AlpacaError):
    """Anything that would touch the live endpoint."""


class AlpacaAuthError(AlpacaError):
    """Keys rejected by Alpaca (401/403) or malformed."""


class AlpacaUnavailable(AlpacaError):
    """Network problem or unexpected API error."""


@dataclass(frozen=True)
class AccountSummary:
    status: str
    equity: Decimal
    buying_power: Decimal
    cash: Decimal
    currency: str = "USD"


def check_key_format(key_id: str, secret: str) -> None:
    key_id, secret = key_id.strip(), secret.strip()
    if key_id.startswith("AK"):
        raise LiveTradingForbidden("live key id (AK...) is not allowed, use paper keys (PK...)")
    if not KEY_ID_RE.match(key_id):
        raise AlpacaAuthError("key id has unexpected format")
    if not SECRET_RE.match(secret):
        raise AlpacaAuthError("secret has unexpected format")


def ensure_paper(client: TradingClient) -> TradingClient:
    base = getattr(client, "_base_url", "")
    base = str(getattr(base, "value", base))
    if base.rstrip("/") != PAPER_URL:
        raise LiveTradingForbidden(f"refusing non-paper Alpaca endpoint: {base!r}")
    return client


def make_trading_client(key_id: str, secret: str) -> TradingClient:
    """The only way to build a TradingClient in this project."""
    check_key_format(key_id, secret)
    client = TradingClient(api_key=key_id.strip(), secret_key=secret.strip(), paper=True)
    return ensure_paper(client)


def _dec(value) -> Decimal:
    return Decimal(str(value)) if value is not None else Decimal("0")


def fetch_account_summary(client: TradingClient) -> AccountSummary:
    """Blocking call: run via asyncio.to_thread from async code."""
    ensure_paper(client)
    try:
        acc = client.get_account()
    except APIError as exc:
        status = None
        try:
            status = exc.status_code
        except Exception:
            pass
        if status in (401, 403):
            raise AlpacaAuthError("Alpaca rejected the keys") from exc
        raise AlpacaUnavailable(f"Alpaca API error (status {status})") from exc
    except Exception as exc:  # requests/network errors
        raise AlpacaUnavailable(f"Alpaca is unreachable: {type(exc).__name__}") from exc
    status = getattr(acc.status, "value", acc.status)
    return AccountSummary(
        status=str(status),
        equity=_dec(acc.equity),
        buying_power=_dec(acc.buying_power),
        cash=_dec(acc.cash),
        currency=str(acc.currency or "USD"),
    )
