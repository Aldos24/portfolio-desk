"""Demo seed data for showing the bots outside market hours.

Writes external trades (source=manual, exactly what «купил …» does in the chat) with
past dates and real historical closes from Alpaca, so the report has returns vs SPY,
Sharpe and a chart, the risk summary has VaR, and the Analyst can be asked about MSFT.

    python -m scripts.seed_demo --dry-run        # show what would be written
    python -m scripts.seed_demo                  # write the seed for the connected user
    python -m scripts.seed_demo --reset          # first remove ALL manual trades of the user

Nothing is sent to Alpaca. Prices: the Alpaca daily close on the trade date
(fallback: the fixed price below, if Alpaca is not connected).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

# (days ago, side, symbol, qty, fallback price)
SEED = [
    (120, "buy", "SPY", "10", "600"),
    (120, "buy", "MSFT", "10", "480"),
    (120, "buy", "NVDA", "30", "140"),
    (120, "buy", "AAPL", "10", "250"),
    (75, "buy", "MSFT", "5", "500"),
    (40, "sell", "NVDA", "10", "150"),
]


def trading_day_on_or_before(series: dict, d: date) -> date | None:
    prior = [x for x in series if x <= d]
    return max(prior) if prior else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tg-id", type=int, help="Telegram user id (default: the connected user)")
    ap.add_argument("--reset", action="store_true",
                    help="delete ALL manual trades of the user before seeding")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    args = ap.parse_args(argv)

    from sqlalchemy import select

    from app.config import get_settings
    from app.core.crypto import Crypto, CryptoNotConfigured
    from app.db.models import AuditLog, Position, Trade, init_db, make_session_factory
    from app.services import ledger
    from app.services.accounts import AccountService
    from app.services.risk import RiskService

    settings = get_settings()
    sf = make_session_factory(init_db(settings.db_url))
    try:
        crypto = Crypto.from_settings(settings)
    except CryptoNotConfigured:
        crypto = None
    accounts = AccountService(sf, crypto)
    tg_id = args.tg_id
    if tg_id is None:
        ids = accounts.connected_user_ids() if crypto else []
        if not ids:
            print("Нет подключённого пользователя: укажи --tg-id (свой Telegram id).")
            return 2
        tg_id = ids[0]

    broker = None
    if crypto is not None:
        try:
            broker = accounts.get_broker(tg_id)
        except Exception as exc:
            print(f"Alpaca недоступна ({type(exc).__name__}) — использую фиксированные цены.")
    risk = RiskService(sf, (lambda tg: broker) if broker else None)
    symbols = sorted({s for _, _, s, _, _ in SEED})
    closes = risk.closes(symbols, broker, calendar_days=200) if broker else {}

    today = date.today()
    plan = []
    for days_ago, side, sym, qty, fallback in SEED:
        d = today - timedelta(days=days_ago)
        series = closes.get(sym) or {}
        day = trading_day_on_or_before(series, d)
        if day is not None:
            price = Decimal(str(round(series[day], 2)))
        else:
            day, price = d, Decimal(fallback)
        plan.append((day, side, sym, Decimal(qty), price))

    print(f"Пользователь {tg_id}. Внешние сделки для демо (в Alpaca ничего не отправляется):")
    for day, side, sym, qty, price in plan:
        print(f"  {day:%d.%m.%Y}  {'купил' if side == 'buy' else 'продал'} {qty} {sym} по ${price}")

    with sf() as s:
        manual = s.scalars(select(Trade).where(Trade.tg_id == tg_id, Trade.source == "manual")).all()
    if manual and not args.reset:
        print(f"\nУ пользователя уже есть {len(manual)} ручных сделок. Запусти с --reset, "
              "чтобы заменить их демо-данными, или удали их в чате через /undo.")
        return 1
    if args.dry_run:
        print("\n--dry-run: ничего не записано.")
        return 0

    with sf() as s:
        if args.reset and manual:
            removed = [{"id": t.id, "symbol": t.symbol, "side": t.side, "qty": str(t.qty),
                        "price": str(t.price), "ts": t.ts.isoformat()} for t in manual]
            for t in s.scalars(select(Trade).where(Trade.tg_id == tg_id, Trade.source == "manual")):
                s.delete(t)
            s.flush()
            # rebuild positions from the remaining (Alpaca) trades
            for p in s.scalars(select(Position).where(Position.tg_id == tg_id)):
                s.delete(p)
            s.flush()
            rest = s.scalars(select(Trade).where(Trade.tg_id == tg_id).order_by(Trade.ts, Trade.id)).all()
            positions, _ = ledger.replay_trades(
                ledger.TradeInput(t.side, t.symbol, t.qty, t.price, t.fees) for t in rest)
            for p in positions.values():
                s.add(Position(tg_id=tg_id, symbol=p.symbol, qty=p.qty, avg_cost=p.avg_cost))
            s.add(AuditLog(tg_id=tg_id, event="demo_seed_reset",
                           payload_json=json.dumps(removed, ensure_ascii=False)))
            print(f"Удалено ручных сделок: {len(removed)} (записано в audit_log).")
        for day, side, sym, qty, price in sorted(plan):
            ts = datetime.combine(day, time(15, 0), tzinfo=timezone.utc)
            ledger.record_trade(s, tg_id, ledger.TradeInput(side, sym, qty, price, ts=ts),
                                source="manual")
        s.add(AuditLog(tg_id=tg_id, event="demo_seed",
                       payload_json=json.dumps([[d.isoformat(), sd, sy, str(q), str(p)]
                                                for d, sd, sy, q, p in plan])))
        s.commit()
    print("\nГотово. В чате: /report all, @RiskManagerQAZBot отчёт, оцени MSFT, /undo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
