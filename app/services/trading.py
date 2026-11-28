"""Order flow: pre-trade checks, submission, fills from trade_updates, manual trades.

Blocking methods (DB + Alpaca HTTP) are plain functions: call them via asyncio.to_thread.
Numbers here are only compared/multiplied for checks; position math lives in ledger.py.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from decimal import Decimal
from typing import Any, Callable

from sqlalchemy import select

from app.adapters.alpaca_client import (
    AssetInfo,
    ClockInfo,
    OrderSpec,
    QuoteInfo,
    SubmittedOrder,
    TradeUpdateInfo,
)
from app.core import events
from app.core.parser.schemas import PlaceOrder, RecordTrade
from app.services import ledger, risk

log = logging.getLogger(__name__)

ZERO = Decimal("0")
FILL_EVENTS = {"fill", "partial_fill"}
FINAL_EVENTS = {"rejected", "canceled", "expired"}
MANUAL_PRICE_TOLERANCE = Decimal("0.20")   # RecordTrade price vs market: ask above 20%


@dataclass
class PreTradeResult:
    intent: PlaceOrder
    asset: AssetInfo | None = None
    clock: ClockInfo | None = None
    quote: QuoteInfo | None = None
    est_price: Decimal | None = None
    est_cost: Decimal | None = None
    buying_power: Decimal | None = None
    position_qty: Decimal | None = None
    risk: risk.RiskDecision | None = None
    problems: list[str] = field(default_factory=list)   # blocking, user-facing (ru)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def market_open(self) -> bool:
        return bool(self.clock and self.clock.is_open)


def _fmt(d: Decimal) -> str:
    return f"${d:,.2f}"


class TradingService:
    def __init__(self, session_factory, broker_provider: Callable[[int], Any],
                 bus: events.EventBus,
                 risk_service: "risk.RiskService | None" = None
                 ) -> None:
        self.session_factory = session_factory
        self.broker_provider = broker_provider
        self.bus = bus
        self.risk_service = risk_service

    # --- 2) + 3) pre-trade --------------------------------------------------------

    def pre_trade(self, tg_id: int, intent: PlaceOrder) -> PreTradeResult:
        """Alpaca checks + risk hook. Raises AlpacaAuthError / AlpacaUnavailable / NotConnected."""
        broker = self.broker_provider(tg_id)
        r = PreTradeResult(intent=intent)
        sym = intent.symbol

        r.asset = broker.get_asset(sym)
        if r.asset is None:
            r.problems.append(f"Тикер {sym} не найден в Alpaca.")
            return r
        if not r.asset.tradable:
            r.problems.append(f"{sym} сейчас недоступен для торговли в Alpaca.")
        fractional = intent.notional is not None or (
            intent.qty is not None and intent.qty != intent.qty.to_integral_value())
        if fractional and not r.asset.fractionable:
            r.problems.append(f"{sym} не поддерживает дробные акции и ордера на сумму в $ — "
                              "укажи целое количество.")

        r.clock = broker.get_clock()
        if not r.clock.is_open:
            r.warnings.append("Рынок закрыт: ордер встанет в очередь и исполнится на открытии.")

        r.quote = broker.latest_quote(sym)
        if intent.type == "limit":
            r.est_price = intent.limit_price
        else:
            r.est_price = r.quote.ask if intent.side == "buy" else r.quote.bid
            if r.est_price is None:
                # no live quote (market closed / thin IEX book): use the last daily close so
                # buying power and risk limits are still checked
                last = self.reference_price(tg_id, sym)
                if last is not None:
                    r.est_price = last
                    r.warnings.append(f"Котировки сейчас нет — сумма оценена по последнему "
                                      f"закрытию ${last:,.2f}.")
                else:
                    r.warnings.append("Нет ни котировки, ни истории цен — сумма и риск-лимиты "
                                      "не проверены.")
        if intent.notional is not None:
            r.est_cost = intent.notional
        elif r.est_price is not None:
            r.est_cost = intent.qty * r.est_price

        acc = broker.account()
        r.buying_power = acc.buying_power
        if intent.side == "buy":
            if r.est_cost is not None and r.est_cost > r.buying_power:
                r.problems.append(f"Не хватает buying power: нужно ~{_fmt(r.est_cost)}, "
                                  f"доступно {_fmt(r.buying_power)}.")
        else:
            r.position_qty = broker.position_qty(sym)
            need_qty = intent.qty
            if need_qty is None and r.est_price:
                need_qty = intent.notional / r.est_price
            if r.position_qty <= 0:
                r.problems.append(f"На счёте нет позиции {sym} — продавать нечего (шорты запрещены).")
            elif need_qty is not None and need_qty > r.position_qty:
                r.problems.append(f"На счёте только {r.position_qty.normalize()} {sym}, "
                                  f"а нужно продать {need_qty.normalize():f} (шорты запрещены).")

        if self.risk_service is None:
            r.risk = risk.RiskDecision()
        else:
            try:
                r.risk = self.risk_service.pre_trade(tg_id, broker, intent, r.est_price)
            except Exception:
                log.exception("risk pre-trade check failed")
                r.risk = risk.RiskDecision(warnings=("Риск-проверка не удалась — лимиты не проверены.",))
        if not r.risk.ok:
            r.problems.extend(r.risk.reasons or ("Риск-лимит нарушен.",))
        r.warnings.extend(r.risk.warnings)
        return r

    # --- 5) submission ------------------------------------------------------------

    def submit(self, tg_id: int, chat_id: int, intent: PlaceOrder, client_order_id: str,
               raw_text: str | None = None) -> SubmittedOrder:
        """Write orders row, send to Alpaca, update status. Raises OrderRejected (status=rejected)."""
        from app.adapters.alpaca_client import OrderRejected
        from app.db.models import Order

        meta = {"intent": intent.model_dump(mode="json"), "chat_id": chat_id}
        with self.session_factory() as s:
            row = Order(tg_id=tg_id, client_order_id=client_order_id, symbol=intent.symbol,
                        side=intent.side, qty=intent.qty, notional=intent.notional,
                        type=intent.type, limit_price=intent.limit_price,
                        status="pending_submit", raw_text=raw_text,
                        parsed_json=json.dumps(meta, ensure_ascii=False))
            s.add(row)
            s.commit()   # UNIQUE(client_order_id): a second submit of the same id fails here
            row_id = row.id

        spec = OrderSpec(symbol=intent.symbol, side=intent.side, client_order_id=client_order_id,
                         qty=intent.qty, notional=intent.notional, type=intent.type,
                         limit_price=intent.limit_price)
        try:
            submitted = self.broker_provider(tg_id).submit_order(spec)
        except OrderRejected as exc:
            self._set_status(row_id, "rejected", reason=exc.reason)
            raise
        except Exception as exc:
            self._set_status(row_id, "submit_failed", reason=repr(exc))
            raise
        self._set_status(row_id, "submitted", alpaca_id=submitted.id)
        return submitted

    def _set_status(self, row_id: int, status: str, **extra) -> None:
        from app.db.models import Order

        with self.session_factory() as s:
            row = s.get(Order, row_id)
            row.status = status
            if extra:
                meta = json.loads(row.parsed_json or "{}")
                meta.update(extra)
                row.parsed_json = json.dumps(meta, ensure_ascii=False)
            s.commit()

    # --- 6) trade_updates ---------------------------------------------------------

    def apply_trade_update(self, tg_id: int, upd: TradeUpdateInfo) -> tuple[str, dict] | None:
        """Persist a trade update. Returns (event_name, payload) to publish, or None.

        Idempotent: the fill quantity is derived from the order's cumulative filled_qty
        minus what is already recorded, so a re-delivered event adds nothing.
        """
        from app.db.models import Order, Trade

        with self.session_factory() as s:
            row = s.scalars(select(Order).where(
                Order.client_order_id == upd.client_order_id)).one_or_none()
            if row is None:
                log.info("trade update for unknown order %s (placed outside the bot)",
                         upd.client_order_id)
                return None
            meta = json.loads(row.parsed_json or "{}")
            base = {"tg_id": row.tg_id, "chat_id": meta.get("chat_id"), "order_id": row.id,
                    "client_order_id": row.client_order_id, "symbol": row.symbol,
                    "side": row.side, "source": "alpaca"}

            if upd.event in FILL_EVENTS:
                # qty is stored as exact decimal TEXT, so sum in Python, not SQL
                recorded = sum(
                    (t.qty for t in s.scalars(select(Trade).where(Trade.order_id == row.id))),
                    ZERO)
                delta = upd.filled_qty - recorded
                price = upd.exec_price
                if delta <= 0 or price is None:
                    return None
                trade = ledger.TradeInput(row.side, row.symbol, delta, price, ZERO, ts=upd.timestamp)
                try:
                    res = ledger.record_trade(s, row.tg_id, trade, source="alpaca", order_id=row.id)
                    position, realized = res.position, res.realized_pnl
                except ledger.OversellError:
                    # Local ledger is behind Alpaca (e.g. position bought before the bot).
                    # Keep the fill; reconciliation (Phase 7) will flag the mismatch.
                    log.warning("ledger oversell on fill of %s; trade stored without position update",
                                row.client_order_id)
                    s.add(Trade(order_id=row.id, tg_id=row.tg_id, symbol=row.symbol,
                                side=row.side, qty=delta, price=price, fees=ZERO,
                                ts=upd.timestamp or datetime.now(timezone.utc), source="alpaca"))
                    position, realized = None, None
                row.status = "filled" if upd.event == "fill" else "partially_filled"
                s.commit()
                return events.ORDER_FILLED, {
                    **base, "qty": delta, "price": price, "filled_qty": upd.filled_qty,
                    "order_qty": upd.order_qty, "partial": upd.event == "partial_fill",
                    "position_qty": position.qty if position else None,
                    "avg_cost": position.avg_cost if position else None,
                    "realized_pnl": realized,
                }

            if upd.event in FINAL_EVENTS:
                if row.status == upd.event:
                    return None
                row.status = upd.event
                s.commit()
                return events.ORDER_UPDATE, {**base, "event": upd.event,
                                             "filled_qty": upd.filled_qty}

            if upd.event in ("new", "accepted") and row.status == "submitted":
                row.status = upd.event
                s.commit()
            return None

    async def handle_trade_update(self, tg_id: int, upd: TradeUpdateInfo) -> None:
        import asyncio

        try:
            out = await asyncio.to_thread(self.apply_trade_update, tg_id, upd)
        except Exception:
            log.exception("failed to apply trade update %s", upd)
            return
        if out:
            await self.bus.publish(*out)

    # --- RecordTrade (external trade, no Alpaca) ----------------------------------

    def record_manual(self, tg_id: int, intent: RecordTrade) -> ledger.TradeResult:
        """Raises ledger.OversellError if selling more than the local ledger holds."""
        ts = None
        if intent.date is not None:
            ts = datetime.combine(intent.date, time(12, 0), tzinfo=timezone.utc)
        trade = ledger.TradeInput(intent.side, intent.symbol, intent.qty, intent.price,
                                  intent.fees, ts=ts)
        with self.session_factory() as s:
            res = ledger.record_trade(s, tg_id, trade, source="manual")
            s.commit()
        return res

    # --- sanity check and undo for manual trades ------------------------------------

    def reference_price(self, tg_id: int, symbol: str, day=None) -> Decimal | None:
        """Market close on/before `day` (default: latest) from the price cache, else a quote.

        None when no market data is available (e.g. Alpaca not connected).
        """
        broker = None
        try:
            broker = self.broker_provider(tg_id)
        except Exception:
            broker = None
        if self.risk_service is not None:
            try:
                series = self.risk_service.closes([symbol], broker).get(symbol) or {}
            except Exception:
                series = {}
            if series:
                dates = [d for d in series if day is None or d <= day]
                if dates:
                    return Decimal(str(series[max(dates)]))
        if broker is not None:
            try:
                q = broker.latest_quote(symbol)
                if q.bid and q.ask:
                    return (q.bid + q.ask) / 2
                return q.ask or q.bid
            except Exception:
                return None
        return None

    def price_deviation(self, tg_id: int, intent: RecordTrade) -> tuple[Decimal, Decimal] | None:
        """(reference price, |deviation| as a fraction) if the entered price is off the market
        by more than MANUAL_PRICE_TOLERANCE, else None."""
        ref = self.reference_price(tg_id, intent.symbol, intent.date)
        if ref is None or ref <= 0:
            return None
        dev = abs(intent.price - ref) / ref
        return (ref, dev) if dev > MANUAL_PRICE_TOLERANCE else None

    def last_manual_trade(self, tg_id: int):
        from app.db.models import Trade

        with self.session_factory() as s:
            return s.scalars(select(Trade).where(Trade.tg_id == tg_id, Trade.source == "manual")
                             .order_by(Trade.id.desc())).first()

    def undo_manual(self, tg_id: int, trade_id: int) -> ledger.PositionState | None:
        """Delete a manual trade and rebuild that symbol's position from the remaining trades.

        Returns the new position (None if flat). Raises ledger.OversellError if later trades
        depend on it (e.g. a sale of those shares) — nothing is changed then.
        """
        from app.db.models import AuditLog, Position, Trade

        with self.session_factory() as s:
            t = s.get(Trade, trade_id)
            if t is None or t.tg_id != tg_id or t.source != "manual":
                raise LookupError("manual trade not found")
            rest = s.scalars(select(Trade).where(Trade.tg_id == tg_id, Trade.symbol == t.symbol,
                                                 Trade.id != t.id)
                             .order_by(Trade.ts, Trade.id)).all()
            positions, _ = ledger.replay_trades(
                ledger.TradeInput(r.side, r.symbol, r.qty, r.price, r.fees) for r in rest)
            new = positions.get(t.symbol)
            row = s.get(Position, (tg_id, t.symbol))
            if new is None:
                if row is not None:
                    s.delete(row)
            elif row is None:
                s.add(Position(tg_id=tg_id, symbol=t.symbol, qty=new.qty, avg_cost=new.avg_cost))
            else:
                row.qty, row.avg_cost = new.qty, new.avg_cost
            s.add(AuditLog(tg_id=tg_id, event="manual_trade_undone", payload_json=json.dumps({
                "trade_id": t.id, "symbol": t.symbol, "side": t.side, "qty": str(t.qty),
                "price": str(t.price), "fees": str(t.fees), "ts": t.ts.isoformat()})))
            s.delete(t)
            s.commit()
            return new
