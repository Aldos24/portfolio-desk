"""Position ledger: average-cost method.

Pure functions (no I/O) on immutable value objects, plus a thin DB layer at the bottom.

Rules (MVP):
- buy:  qty1 = q0 + q;  avg_cost1 = (q0*p0 + q*p + fees) / (q0 + q)   (fees capitalised)
- sell: qty1 = q0 - q;  avg_cost unchanged;  realized = (p - avg_cost)*q - fees
- full close resets avg_cost to 0 (an empty position has no cost basis)
- selling more than held -> OversellError (no shorts in MVP)

All money/qty values are Decimal. float is rejected to avoid silent precision loss.
No rounding happens here; rounding is a presentation concern.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Iterable, Literal, Mapping

ZERO = Decimal("0")
Side = Literal["buy", "sell"]


class LedgerError(ValueError):
    """Invalid ledger operation."""


class OversellError(LedgerError):
    """Attempt to sell more than the current position (shorts are not allowed)."""


class MissingPriceError(LedgerError):
    """No current price for a symbol held in the portfolio."""


def to_decimal(value, name: str = "value") -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name}: use Decimal/str/int, not {type(value).__name__}")
    if isinstance(value, (int, str)):
        try:
            return Decimal(value)
        except Exception as exc:  # decimal.InvalidOperation
            raise LedgerError(f"{name}: cannot parse {value!r} as Decimal") from exc
    raise LedgerError(f"{name}: unsupported type {type(value).__name__}")


def _norm_symbol(symbol: str) -> str:
    s = (symbol or "").strip().upper()
    if not s:
        raise LedgerError("symbol is empty")
    return s


@dataclass(frozen=True)
class PositionState:
    symbol: str
    qty: Decimal = ZERO
    avg_cost: Decimal = ZERO

    def __post_init__(self):
        object.__setattr__(self, "symbol", _norm_symbol(self.symbol))
        object.__setattr__(self, "qty", to_decimal(self.qty, "qty"))
        object.__setattr__(self, "avg_cost", to_decimal(self.avg_cost, "avg_cost"))
        if self.qty < 0:
            raise LedgerError("position qty cannot be negative (no shorts)")
        if self.avg_cost < 0:
            raise LedgerError("avg_cost cannot be negative")

    @property
    def is_flat(self) -> bool:
        return self.qty == 0

    @property
    def cost_basis(self) -> Decimal:
        return self.qty * self.avg_cost


@dataclass(frozen=True)
class TradeInput:
    side: Side
    symbol: str
    qty: Decimal
    price: Decimal
    fees: Decimal = ZERO
    ts: datetime | None = field(default=None, compare=False)

    def __post_init__(self):
        if self.side not in ("buy", "sell"):
            raise LedgerError(f"side must be 'buy' or 'sell', got {self.side!r}")
        object.__setattr__(self, "symbol", _norm_symbol(self.symbol))
        object.__setattr__(self, "qty", to_decimal(self.qty, "qty"))
        object.__setattr__(self, "price", to_decimal(self.price, "price"))
        object.__setattr__(self, "fees", to_decimal(self.fees, "fees"))
        if self.qty <= 0:
            raise LedgerError("trade qty must be > 0")
        if self.price <= 0:
            raise LedgerError("trade price must be > 0")
        if self.fees < 0:
            raise LedgerError("fees cannot be negative")


@dataclass(frozen=True)
class TradeResult:
    position: PositionState
    realized_pnl: Decimal


def apply_trade(position: PositionState | None, trade: TradeInput) -> TradeResult:
    """Apply one trade to a position and return the new position + realized P&L."""
    if position is None:
        position = PositionState(trade.symbol)
    if position.symbol != trade.symbol:
        raise LedgerError(f"symbol mismatch: position {position.symbol}, trade {trade.symbol}")

    q0, p0 = position.qty, position.avg_cost

    if trade.side == "buy":
        q1 = q0 + trade.qty
        avg1 = (q0 * p0 + trade.qty * trade.price + trade.fees) / q1
        return TradeResult(PositionState(trade.symbol, q1, avg1), ZERO)

    # sell
    if trade.qty > q0:
        raise OversellError(
            f"cannot sell {trade.qty} {trade.symbol}: position is {q0} (shorts are not allowed)"
        )
    realized = (trade.price - p0) * trade.qty - trade.fees
    q1 = q0 - trade.qty
    avg1 = p0 if q1 > 0 else ZERO
    return TradeResult(PositionState(trade.symbol, q1, avg1), realized)


def replay_trades(trades: Iterable[TradeInput]) -> tuple[dict[str, PositionState], Decimal]:
    """Rebuild positions from a chronological trade list. Returns (open positions, total realized)."""
    positions: dict[str, PositionState] = {}
    realized = ZERO
    for t in trades:
        res = apply_trade(positions.get(t.symbol), t)
        realized += res.realized_pnl
        if res.position.is_flat:
            positions.pop(t.symbol, None)
        else:
            positions[t.symbol] = res.position
    return positions, realized


def unrealized_pnl(position: PositionState, price) -> Decimal:
    """(price - avg_cost) * qty."""
    price = to_decimal(price, "price")
    return (price - position.avg_cost) * position.qty


def market_value(position: PositionState, price) -> Decimal:
    return position.qty * to_decimal(price, "price")


def _price_for(symbol: str, prices: Mapping[str, Decimal]) -> Decimal:
    if symbol not in prices:
        raise MissingPriceError(f"no current price for {symbol}")
    return to_decimal(prices[symbol], f"price[{symbol}]")


def _open(positions: Iterable[PositionState]) -> list[PositionState]:
    return [p for p in positions if not p.is_flat]


def portfolio_value(positions: Iterable[PositionState], prices: Mapping[str, Decimal],
                    cash=ZERO) -> Decimal:
    """Sum of qty*price over open positions, plus cash."""
    total = to_decimal(cash, "cash")
    for p in _open(positions):
        total += market_value(p, _price_for(p.symbol, prices))
    return total


def portfolio_unrealized_pnl(positions: Iterable[PositionState],
                             prices: Mapping[str, Decimal]) -> Decimal:
    return sum(
        (unrealized_pnl(p, _price_for(p.symbol, prices)) for p in _open(positions)), ZERO
    )


def position_weights(positions: Iterable[PositionState], prices: Mapping[str, Decimal],
                     cash=ZERO) -> dict[str, Decimal]:
    """Weight of each open position in total portfolio value (cash included in denominator).

    Weights of positions sum to 1 - cash/total. Empty / zero-value portfolio -> {}.
    """
    open_pos = _open(positions)
    total = portfolio_value(open_pos, prices, cash)
    if total == 0:
        return {}
    return {
        p.symbol: market_value(p, _price_for(p.symbol, prices)) / total for p in open_pos
    }


# ---------------------------------------------------------------------------
# Thin DB layer. Does NOT commit: the caller owns the transaction.
# ---------------------------------------------------------------------------

def load_position(session, tg_id: int, symbol: str) -> PositionState | None:
    from app.db.models import Position

    row = session.get(Position, (tg_id, _norm_symbol(symbol)))
    if row is None:
        return None
    return PositionState(row.symbol, row.qty, row.avg_cost)


def load_positions(session, tg_id: int) -> dict[str, PositionState]:
    from sqlalchemy import select

    from app.db.models import Position

    rows = session.scalars(select(Position).where(Position.tg_id == tg_id)).all()
    return {r.symbol: PositionState(r.symbol, r.qty, r.avg_cost) for r in rows}


def record_trade(session, tg_id: int, trade: TradeInput, *,
                 source: Literal["alpaca", "manual"], order_id: int | None = None) -> TradeResult:
    """Persist a trade and update (or delete, on full close) the position row.

    Validation (incl. oversell) runs before anything is written.
    """
    from app.db.models import Position, Trade

    if source not in ("alpaca", "manual"):
        raise LedgerError(f"source must be 'alpaca' or 'manual', got {source!r}")

    result = apply_trade(load_position(session, tg_id, trade.symbol), trade)

    trade_row = Trade(
        order_id=order_id, tg_id=tg_id, symbol=trade.symbol, side=trade.side,
        qty=trade.qty, price=trade.price, fees=trade.fees, source=source,
    )
    if trade.ts is not None:
        trade_row.ts = trade.ts
    session.add(trade_row)

    row = session.get(Position, (tg_id, trade.symbol))
    if result.position.is_flat:
        if row is not None:
            session.delete(row)
    elif row is None:
        session.add(Position(tg_id=tg_id, symbol=trade.symbol,
                             qty=result.position.qty, avg_cost=result.position.avg_cost))
    else:
        row.qty = result.position.qty
        row.avg_cost = result.position.avg_cost

    session.flush()
    return result
