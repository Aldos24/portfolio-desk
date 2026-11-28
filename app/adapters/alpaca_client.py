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


# ---------------------------------------------------------------------------
# Broker facade used by the trading service (Phase 5). Blocking: use to_thread.
# ---------------------------------------------------------------------------

from datetime import datetime  # noqa: E402

from alpaca.common.enums import BaseURL as _BaseURL  # noqa: E402

STREAM_PAPER_URL = _BaseURL.TRADING_STREAM_PAPER.value


class OrderRejected(AlpacaError):
    """Alpaca refused the order; .reason is the text from the API response."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class NoPosition(AlpacaError):
    """No open position in the symbol."""


@dataclass(frozen=True)
class AssetInfo:
    symbol: str
    name: str
    tradable: bool
    fractionable: bool


@dataclass(frozen=True)
class ClockInfo:
    is_open: bool
    next_open: datetime | None
    next_close: datetime | None


@dataclass(frozen=True)
class QuoteInfo:
    bid: Decimal | None
    ask: Decimal | None


@dataclass(frozen=True)
class OrderSpec:
    symbol: str
    side: str                     # buy | sell
    client_order_id: str
    qty: Decimal | None = None
    notional: Decimal | None = None
    type: str = "market"          # market | limit
    limit_price: Decimal | None = None


@dataclass(frozen=True)
class SubmittedOrder:
    id: str
    client_order_id: str
    status: str


@dataclass(frozen=True)
class TradeUpdateInfo:
    """Normalised trade_updates event."""

    event: str                    # fill | partial_fill | rejected | canceled | expired | new ...
    client_order_id: str
    symbol: str
    side: str
    exec_qty: Decimal | None      # qty of THIS execution (fills only)
    exec_price: Decimal | None
    filled_qty: Decimal           # cumulative filled qty of the order
    order_qty: Decimal | None
    timestamp: datetime | None = None


def _api_reason(exc: APIError) -> str:
    try:
        msg = exc.message
    except Exception:
        msg = None
    return str(msg or exc)


def _status_of(exc: APIError) -> int | None:
    try:
        return exc.status_code
    except Exception:
        return None


def _enum(v) -> str:
    return str(getattr(v, "value", v))


def _optdec(v) -> Decimal | None:
    return None if v is None else Decimal(str(v))


def _wrap(fn, *args):
    try:
        return fn(*args)
    except APIError as exc:
        if _status_of(exc) in (401, 403):
            raise AlpacaAuthError("Alpaca rejected the keys") from exc
        raise AlpacaUnavailable(f"Alpaca API error: {_api_reason(exc)}") from exc
    except AlpacaError:
        raise
    except Exception as exc:
        raise AlpacaUnavailable(f"Alpaca is unreachable: {type(exc).__name__}") from exc


class AlpacaBroker:
    """Thin paper-only wrapper over TradingClient + StockHistoricalDataClient."""

    def __init__(self, key_id: str, secret: str) -> None:
        from alpaca.data.historical import StockHistoricalDataClient

        self.trading = make_trading_client(key_id, secret)
        self.data = StockHistoricalDataClient(api_key=key_id.strip(), secret_key=secret.strip())

    def get_asset(self, symbol: str) -> AssetInfo | None:
        try:
            a = self.trading.get_asset(symbol)
        except APIError as exc:
            if _status_of(exc) in (404, 422):
                return None
            if _status_of(exc) in (401, 403):
                raise AlpacaAuthError("Alpaca rejected the keys") from exc
            raise AlpacaUnavailable(f"Alpaca API error: {_api_reason(exc)}") from exc
        except Exception as exc:
            raise AlpacaUnavailable(f"Alpaca is unreachable: {type(exc).__name__}") from exc
        return AssetInfo(a.symbol, a.name or a.symbol, bool(a.tradable), bool(a.fractionable))

    def get_clock(self) -> ClockInfo:
        c = _wrap(self.trading.get_clock)
        return ClockInfo(bool(c.is_open), c.next_open, c.next_close)

    def latest_quote(self, symbol: str) -> QuoteInfo:
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockLatestQuoteRequest

        req = StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX)
        q = _wrap(self.data.get_stock_latest_quote, req)[symbol]
        bid, ask = _optdec(q.bid_price), _optdec(q.ask_price)
        return QuoteInfo(bid if bid else None, ask if ask else None)

    def account(self) -> AccountSummary:
        return fetch_account_summary(self.trading)

    def position_qty(self, symbol: str) -> Decimal:
        try:
            p = self.trading.get_open_position(symbol)
        except APIError as exc:
            if _status_of(exc) == 404:
                return Decimal("0")
            raise AlpacaUnavailable(f"Alpaca API error: {_api_reason(exc)}") from exc
        except Exception as exc:
            raise AlpacaUnavailable(f"Alpaca is unreachable: {type(exc).__name__}") from exc
        return Decimal(str(p.qty))

    def positions(self) -> dict[str, Decimal]:
        """All open positions: {symbol: qty}."""
        return {p.symbol: Decimal(str(p.qty)) for p in _wrap(self.trading.get_all_positions)}

    def daily_closes(self, symbols, start, end) -> dict:
        return _daily_closes(self.data, list(symbols), start, end)

    def submit_order(self, spec: OrderSpec) -> SubmittedOrder:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

        common = dict(
            symbol=spec.symbol,
            side=OrderSide.BUY if spec.side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,   # DAY works for fractional/notional and when closed
            client_order_id=spec.client_order_id,
        )
        if spec.qty is not None:
            common["qty"] = float(spec.qty)
        else:
            common["notional"] = float(spec.notional)
        if spec.type == "limit":
            req = LimitOrderRequest(limit_price=float(spec.limit_price), **common)
        else:
            req = MarketOrderRequest(**common)
        ensure_paper(self.trading)
        try:
            o = self.trading.submit_order(req)
        except APIError as exc:
            if _status_of(exc) == 401:
                raise AlpacaAuthError("Alpaca rejected the keys") from exc
            # 403 here usually means "insufficient buying power" etc. -> show the API reason
            raise OrderRejected(_api_reason(exc)) from exc
        except Exception as exc:
            raise AlpacaUnavailable(f"Alpaca is unreachable: {type(exc).__name__}") from exc
        return SubmittedOrder(str(o.id), o.client_order_id, _enum(o.status))


def convert_trade_update(u) -> TradeUpdateInfo:
    o = u.order
    return TradeUpdateInfo(
        event=_enum(u.event),
        client_order_id=str(o.client_order_id),
        symbol=str(o.symbol),
        side=_enum(o.side),
        exec_qty=_optdec(u.qty),
        exec_price=_optdec(u.price),
        filled_qty=_optdec(o.filled_qty) or Decimal("0"),
        order_qty=_optdec(o.qty),
        timestamp=u.timestamp,
    )


def make_trade_stream(key_id: str, secret: str):
    """Paper-only TradingStream (websocket trade_updates)."""
    from alpaca.trading.stream import TradingStream

    check_key_format(key_id, secret)
    stream = TradingStream(key_id.strip(), secret.strip(), paper=True)
    endpoint = str(getattr(stream._endpoint, "value", stream._endpoint))
    if endpoint.rstrip("/") != STREAM_PAPER_URL:
        raise LiveTradingForbidden(f"refusing non-paper stream endpoint: {endpoint!r}")
    return stream


def _daily_closes(data_client, symbols: list[str], start, end) -> dict:
    """{symbol: [(date, close Decimal), ...]} of split-adjusted daily bars (IEX feed)."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame.Day,
                           start=datetime.combine(start, datetime.min.time()),
                           end=datetime.combine(end, datetime.min.time()),
                           feed=DataFeed.IEX, adjustment=Adjustment.ALL)
    barset = _wrap(data_client.get_stock_bars, req)
    data = getattr(barset, "data", {}) or {}
    return {sym: [(b.timestamp.date(), Decimal(str(b.close))) for b in bars]
            for sym, bars in data.items()}

