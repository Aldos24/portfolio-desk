"""Reconciliation: Alpaca positions vs the local ledger.

Two checks per user:
1. ledger integrity — the positions table must equal a replay of the trades table
   (catches manual edits of the DB or a half-applied write);
2. broker — Alpaca qty must equal the net qty of the bot's own Alpaca fills
   (source=alpaca). Manual trades (source=manual) are external by definition and
   are not expected at Alpaca.
Any mismatch is written to audit_log; the Reporter is told when the set changes.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable, Mapping

from app.services import ledger

log = logging.getLogger(__name__)

ZERO = Decimal("0")
EPS = Decimal("0.000001")


@dataclass(frozen=True)
class Mismatch:
    kind: str           # "ledger" | "broker"
    symbol: str
    expected: Decimal   # ledger: replay of trades; broker: bot's Alpaca fills
    actual: Decimal     # ledger: positions table;  broker: Alpaca

    def text(self) -> str:
        e, a = format(self.expected.normalize(), "f"), format(self.actual.normalize(), "f")
        if self.kind == "ledger":
            return f"Учёт {self.symbol}: в таблице positions {a}, а по сделкам {e}"
        return f"{self.symbol}: в Alpaca {a}, а по сделкам бота {e}"

    def as_dict(self) -> dict:
        return {"kind": self.kind, "symbol": self.symbol,
                "expected": str(self.expected), "actual": str(self.actual)}


def _net_qty(trades: Iterable[ledger.TradeInput]) -> dict[str, Decimal]:
    out: dict[str, Decimal] = {}
    for t in trades:
        out[t.symbol] = out.get(t.symbol, ZERO) + (t.qty if t.side == "buy" else -t.qty)
    return out


def reconcile(alpaca: Mapping[str, Decimal] | None,
              positions: Mapping[str, ledger.PositionState],
              trades: list[tuple[ledger.TradeInput, str]]) -> list[Mismatch]:
    """trades: chronological (TradeInput, source). alpaca=None skips the broker check."""
    out: list[Mismatch] = []
    try:
        replayed, _ = ledger.replay_trades(t for t, _ in trades)
    except ledger.LedgerError as exc:      # trades themselves inconsistent (oversell)
        log.warning("reconcile: trade replay failed: %s", exc)
        replayed = {}
    for sym in sorted(set(replayed) | set(positions)):
        exp = replayed.get(sym)
        act = positions.get(sym)
        exp_q = exp.qty if exp else ZERO
        act_q = act.qty if act else ZERO
        if abs(exp_q - act_q) > EPS or (exp and act and abs(exp.avg_cost - act.avg_cost) > EPS):
            out.append(Mismatch("ledger", sym, exp_q, act_q))
    if alpaca is not None:
        bot = _net_qty(t for t, src in trades if src == "alpaca")
        for sym in sorted(set(bot) | set(alpaca)):
            exp_q, act_q = bot.get(sym, ZERO), alpaca.get(sym, ZERO)
            if abs(exp_q - act_q) > EPS:
                out.append(Mismatch("broker", sym, exp_q, act_q))
    return out


def mismatch_text(items: list[Mismatch]) -> str:
    lines = ["🧾 Сверка с Alpaca: найдено расхождение"]
    lines.extend("• " + m.text() for m in items)
    lines.append("Записал в audit_log. Позиции, купленные мимо бота, можно внести "
                 "фразой «купил N TICKER по цене».")
    return "\n".join(lines)


class ReconciliationService:
    """Blocking: call via asyncio.to_thread."""

    def __init__(self, session_factory, broker_provider=None) -> None:
        self.session_factory = session_factory
        self.broker_provider = broker_provider
        self._last: dict[int, frozenset] = {}

    def _load(self, tg_id: int):
        from sqlalchemy import select

        from app.db.models import Trade

        with self.session_factory() as s:
            positions = ledger.load_positions(s, tg_id)
            rows = s.scalars(select(Trade).where(Trade.tg_id == tg_id)
                             .order_by(Trade.ts, Trade.id)).all()
            trades = [(ledger.TradeInput(r.side, r.symbol, r.qty, r.price, r.fees), r.source)
                      for r in rows]
        return positions, trades

    def check(self, tg_id: int) -> list[Mismatch]:
        """Run both checks, write mismatches to audit_log. Raises if Alpaca is down."""
        positions, trades = self._load(tg_id)
        alpaca = None
        if self.broker_provider is not None:
            from app.services.accounts import NotConnected
            try:
                broker = self.broker_provider(tg_id)
            except NotConnected:
                broker = None
            if broker is not None:
                alpaca = broker.positions()
        items = reconcile(alpaca, positions, trades)
        if items:
            from app.db.models import AuditLog
            with self.session_factory() as s:
                s.add(AuditLog(tg_id=tg_id, event="reconciliation_mismatch",
                               payload_json=json.dumps([m.as_dict() for m in items],
                                                       ensure_ascii=False)))
                s.commit()
            log.warning("reconciliation: %d mismatch(es) for user %s", len(items), tg_id)
        return items

    def check_and_diff(self, tg_id: int) -> tuple[list[Mismatch], bool]:
        """(mismatches, changed since the previous run) — used by the hourly job."""
        items = self.check(tg_id)
        key = frozenset((m.kind, m.symbol, m.expected, m.actual) for m in items)
        changed = self._last.get(tg_id, frozenset()) != key
        self._last[tg_id] = key
        return items, changed

    def users(self) -> list[int]:
        from sqlalchemy import select

        from app.db.models import Position, Trade, User

        with self.session_factory() as s:
            ids = set(s.scalars(select(Trade.tg_id).distinct()))
            ids |= set(s.scalars(select(Position.tg_id).distinct()))
            ids |= set(s.scalars(select(User.tg_id).where(User.alpaca_key_enc.is_not(None))))
        return sorted(ids)
