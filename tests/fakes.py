"""Shared test doubles: a fake Alpaca broker (no network)."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from app.adapters.alpaca_client import (
    AccountSummary,
    AlpacaUnavailable,
    AssetInfo,
    ClockInfo,
    OrderRejected,
    QuoteInfo,
    SubmittedOrder,
)

NEXT_OPEN = datetime(2026, 11, 30, 14, 30, tzinfo=timezone.utc)  # 19:30 Almaty


class FakeBroker:
    def __init__(self, *, found=True, tradable=True, fractionable=True, is_open=True,
                 bid="189.90", ask="190.10", buying_power="100000",
                 positions: dict[str, str] | None = None, reject: str | None = None,
                 unavailable: bool = False, closes: dict | None = None,
                 cash: str | None = None) -> None:
        self.found, self.tradable, self.fractionable = found, tradable, fractionable
        self.is_open = is_open
        self.bid = Decimal(bid) if bid else None
        self.ask = Decimal(ask) if ask else None
        self.buying_power = Decimal(buying_power)
        self.positions = {k: Decimal(v) for k, v in (positions or {}).items()}
        self.reject = reject
        self.unavailable = unavailable
        self.submitted = []
        self.closes = closes or {}
        self.cash = Decimal(cash) if cash is not None else None
        self.bars_calls = []

    def _check(self):
        if self.unavailable:
            raise AlpacaUnavailable("down")

    def get_asset(self, symbol):
        self._check()
        if not self.found:
            return None
        return AssetInfo(symbol, f"{symbol} Inc.", self.tradable, self.fractionable)

    def get_clock(self):
        self._check()
        return ClockInfo(self.is_open, NEXT_OPEN, None)

    def latest_quote(self, symbol):
        self._check()
        return QuoteInfo(self.bid, self.ask)

    def account(self):
        self._check()
        bp = self.buying_power
        return AccountSummary("ACTIVE", bp, bp, self.cash if self.cash is not None else bp)

    def position_qty(self, symbol):
        self._check()
        return self.positions.get(symbol, Decimal("0"))

    def daily_closes(self, symbols, start, end):
        self.bars_calls.append(list(symbols))
        return {s: self.closes[s] for s in symbols if s in self.closes}

    def submit_order(self, spec):
        self._check()
        if self.reject:
            raise OrderRejected(self.reject)
        self.submitted.append(spec)
        return SubmittedOrder(f"alpaca-{len(self.submitted)}", spec.client_order_id, "accepted")
