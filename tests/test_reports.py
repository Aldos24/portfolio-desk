"""Phase 7: reports (Sharpe, returns vs SPY, P&L), reconciliation, Reporter bot. No network.
Expected numbers are computed by hand in comments."""
from __future__ import annotations

import asyncio
import json
from datetime import date
from decimal import Decimal as D

import httpx
import pytest
from sqlalchemy import select

from app.adapters.fred import FredClient, risk_free_rate
from app.bots import reporter as reporter_bot
from app.core.roles import Role
from app.db.models import AuditLog, Position, init_db, make_session_factory
from app.services import ledger
from app.services.reconciliation import ReconciliationService, reconcile
from app.services.reports import (
    TradeRow,
    build_portfolio_report,
    cumulative_return,
    realized_by_trade,
    render_chart,
    report_text,
    sharpe_ratio,
    value_series,
)
from app.services.risk import RiskService
from tests.fakes import FakeBroker
from tests.test_bots import USERNAMES, env, private  # noqa: F401  (pytest fixture)

D1, D2, D3 = date(2026, 11, 24), date(2026, 11, 25), date(2026, 11, 26)


# --- Sharpe / returns ---------------------------------------------------------------

def test_sharpe_hand_example():
    # r = [1%, -0.5%, 2%, 0%]; mean = 0.025/4 = 0.00625
    # deviations: 0.00375, -0.01125, 0.01375, -0.00625
    # squares sum = 1.40625e-5 + 1.265625e-4 + 1.890625e-4 + 3.90625e-5 = 3.6875e-4
    # sample var = 3.6875e-4 / 3 = 1.2291667e-4 -> sd = 0.01108678
    # Sharpe = 0.00625 / 0.01108678 * sqrt(252) = 0.563735 * 15.874508 = 8.94904
    r = [0.01, -0.005, 0.02, 0.0]
    assert sharpe_ratio(r, 0.0) == pytest.approx(8.94904, rel=1e-5)
    # rf = 2.52% a year -> 0.0001 a day; excess mean = 0.00615 (sd unchanged)
    # Sharpe = 0.00615 / 0.01108678 * 15.874508 = 8.80583
    assert sharpe_ratio(r, 0.0252) == pytest.approx(8.80583, rel=1e-5)
    assert sharpe_ratio([0.01]) is None
    assert sharpe_ratio([0.01, 0.01]) is None   # zero volatility


def test_cumulative_return():
    # (1 + 10%) * (1 - 10%) - 1 = 1.1 * 0.9 - 1 = -1%
    assert cumulative_return([0.10, -0.10]) == pytest.approx(-0.01)


TRADES = [
    TradeRow(D1, "buy", "AAPL", D("10"), D("100")),
    TradeRow(D2, "buy", "AAPL", D("10"), D("110")),
    TradeRow(D3, "sell", "AAPL", D("5"), D("99")),
]
CLOSES = {"AAPL": {D1: 100.0, D2: 110.0, D3: 99.0},
          "SPY": {D1: 400.0, D2: 402.0, D3: 404.0}}


def test_time_weighted_returns_ignore_cash_flows():
    # end-of-day holdings: D1 10, D2 20, D3 15
    # values: D1 10*100 = 1000, D2 20*110 = 2200, D3 15*99 = 1485
    # r(D1->D2) uses D1 holdings: 10*110/(10*100) - 1 = +10%   (buying 10 more is not "return")
    # r(D2->D3) uses D2 holdings: 20*99/(20*110) - 1 = -10%
    days, values, rets = value_series(TRADES, CLOSES, [D1, D2, D3])
    assert days == [D1, D2, D3]
    assert values == pytest.approx([1000, 2200, 1485])
    assert rets == pytest.approx([0.10, -0.10])


def test_realized_by_trade():
    # avg after two buys = (1000 + 1100)/20 = 105; sell 5 @ 99 -> (99 - 105) * 5 = -30
    assert realized_by_trade(TRADES) == [(D1, D("0")), (D2, D("0")), (D3, D("-30"))]


def test_portfolio_report_all_period():
    positions = {"AAPL": ledger.PositionState("AAPL", D("15"), D("105"))}
    rep = build_portfolio_report("all", TRADES, positions, CLOSES, D("500"), D("0.043"),
                                 "RF_FALLBACK", today=D3)
    # return = 1.1 * 0.9 - 1 = -1%; SPY = 404/400 - 1 = +1%; diff = -2 p.p.
    assert rep.ret == pytest.approx(-0.01)
    assert rep.spy_ret == pytest.approx(0.01)
    # positions value = 15 * 99 = 1485; total = 1485 + 500 = 1985
    assert rep.positions_value == D("1485") and rep.total == D("1985")
    # unrealized = (99 - 105) * 15 = -90; realized = -30
    assert rep.unrealized == D("-90") and rep.realized == D("-30")
    assert rep.top[0].symbol == "AAPL"
    assert rep.top[0].weight == D("1485") / D("1985")
    text = report_text(rep)
    assert "Доходность: -1.00% · SPY: +1.00% · разница -2.00 п.п." in text
    assert "реализованный -$30.00" in text and "нереализованный -$90.00" in text
    assert "1. AAPL — $1,485.00 (74.8%)" in text
    png = render_chart(rep)
    assert png.startswith(b"\x89PNG")


def test_portfolio_report_day_period():
    positions = {"AAPL": ledger.PositionState("AAPL", D("15"), D("105"))}
    rep = build_portfolio_report("day", TRADES, positions, CLOSES, D("0"), D("0.043"),
                                 "RF_FALLBACK", today=D3)
    # last two closes only: return -10%; realized on D3 = -30
    assert (rep.start, rep.end) == (D2, D3)
    assert rep.ret == pytest.approx(-0.10)
    assert rep.spy_ret == pytest.approx(404 / 402 - 1)
    assert rep.realized == D("-30") and rep.sharpe is None


def test_report_without_trades():
    rep = build_portfolio_report("week", [], {}, {}, D("1000"), D("0.04"), "x", today=D3)
    assert "Сделок ещё нет" in report_text(rep) and render_chart(rep) is None


# --- FRED -------------------------------------------------------------------------

def test_fred_latest_and_fallback():
    def handler(request):
        assert request.url.params["series_id"] == "DGS10"
        return httpx.Response(200, json={"observations": [{"value": "."}, {"value": "4.25"}]})

    fred = FredClient("k", http=httpx.Client(transport=httpx.MockTransport(handler)))
    assert risk_free_rate(fred, D("0.043")) == (D("0.0425"), "FRED DGS10")
    assert risk_free_rate(FredClient(None), D("0.043")) == (D("0.043"), "RF_FALLBACK")

    def broken(request):
        return httpx.Response(500)
    bad = FredClient("k", http=httpx.Client(transport=httpx.MockTransport(broken)))
    assert risk_free_rate(bad, D("0.043"))[1] == "RF_FALLBACK"


# --- reconciliation -----------------------------------------------------------------

def T(side, sym, qty, price="100"):
    return ledger.TradeInput(side, sym, D(qty), D(price))


def test_reconcile_pure():
    trades = [(T("buy", "AAPL", "10"), "alpaca"), (T("buy", "NVDA", "20"), "manual")]
    positions = {"AAPL": ledger.PositionState("AAPL", D("10"), D("100")),
                 "NVDA": ledger.PositionState("NVDA", D("20"), D("100"))}
    # consistent: manual NVDA is not expected at Alpaca
    assert reconcile({"AAPL": D("10")}, positions, trades) == []
    # Alpaca has 12 AAPL (bought outside the bot) and MSFT
    items = reconcile({"AAPL": D("12"), "MSFT": D("3")}, positions, trades)
    assert [(m.kind, m.symbol, m.expected, m.actual) for m in items] == [
        ("broker", "AAPL", D("10"), D("12")), ("broker", "MSFT", D("0"), D("3"))]


@pytest.fixture
def sf():
    engine = init_db("sqlite://")
    yield make_session_factory(engine)
    engine.dispose()


def test_reconciliation_catches_manual_db_edit(sf):
    with sf() as s:
        ledger.record_trade(s, 1, T("buy", "AAPL", "10"), source="alpaca")
        s.commit()
    broker = FakeBroker()
    broker.positions = {"AAPL": D("10")}
    svc = ReconciliationService(sf, lambda tg: type("B", (), {"positions": lambda self: broker.positions})())
    assert svc.check(1) == []

    # someone edits the DB by hand
    with sf() as s:
        s.get(Position, (1, "AAPL")).qty = D("25")
        s.commit()
    items, changed = svc.check_and_diff(1)
    assert [m.text() for m in items] == [
        "Учёт AAPL: в таблице positions 25, а по сделкам 10"]
    assert changed
    with sf() as s:
        row = s.scalars(select(AuditLog).where(AuditLog.event == "reconciliation_mismatch")).one()
        assert json.loads(row.payload_json)[0]["actual"] == "25"
    # same mismatch an hour later -> logged again but not "changed" (no repeated chat message)
    _, changed = svc.check_and_diff(1)
    assert not changed


def test_hourly_job_posts_only_on_change(sf):
    with sf() as s:
        ledger.record_trade(s, 1, T("buy", "AAPL", "10"), source="alpaca")
        s.commit()
    positions = {"AAPL": D("7")}
    svc = ReconciliationService(sf, lambda tg: type("B", (), {"positions": lambda self: positions})())
    said = []

    class Sp:
        async def say(self, role, chat, text, **kw):
            said.append((role, chat, text))

    asyncio.run(reporter_bot.hourly_reconciliation(Sp(), svc, -100))
    asyncio.run(reporter_bot.hourly_reconciliation(Sp(), svc, -100))
    assert len(said) == 1
    assert said[0][0] == Role.REPORTER and "AAPL: в Alpaca 7, а по сделкам бота 10" in said[0][2]


# --- Reporter bot ---------------------------------------------------------------------

class CaptureSpeaker:
    def __init__(self):
        self.texts, self.photos = [], []

    async def say(self, role, chat_id, text, **kw):
        self.texts.append((role, text))

    async def send_photo(self, role, chat_id, png, caption=None, filename="x.png"):
        self.photos.append((role, png[:4], filename))


def test_send_report_with_chart(sf):
    with sf() as s:
        for t in TRADES:
            ledger.record_trade(s, 1, ledger.TradeInput(t.side, t.symbol, t.qty, t.price),
                                source="manual")
        s.commit()
    from datetime import datetime, time, timezone
    from app.db.models import Trade
    with sf() as s:   # put trade dates on D1..D3
        for row, t in zip(s.scalars(select(Trade).order_by(Trade.id)), TRADES):
            row.ts = datetime.combine(t.day, time(12), tzinfo=timezone.utc)
        s.commit()
    bars = {sym: [(d, D(str(v))) for d, v in series.items()] for sym, series in CLOSES.items()}
    broker = FakeBroker(closes=bars, cash="500")
    risk = RiskService(sf, lambda tg: broker, today=lambda: D3)
    from app.services.reports import ReportService
    reports = ReportService(sf, risk, lambda: (D("0.043"), "RF_FALLBACK"), today=lambda: D3)
    sp = CaptureSpeaker()
    asyncio.run(reporter_bot.send_report(sp, reports, -100, 1, "all"))
    (role, text), = sp.texts
    assert role == Role.REPORTER and text.startswith("🧾 Отчёт за всё время (24.11–26.11)")
    assert "SPY: +1.00%" in text
    assert sp.photos == [(Role.REPORTER, b"\x89PNG", "portfolio_all.png")]


def test_report_command_via_trader(env):
    env["feed"](Role.TRADER, "/report week")
    env["feed"](Role.TRADER, "отчёт за неделю")
    env["feed"](Role.TRADER, f"@{USERNAMES[Role.REPORTER]} отчёт")
    texts = env["by"](Role.REPORTER)
    assert len(texts) == 3
    assert texts[0].startswith("🧾 Отчёт за неделю") and texts[2].startswith("🧾 Отчёт за день")
    assert all("Сделок ещё нет" in t for t in texts)
    assert env["by"](Role.TRADER) == []


def test_reconcile_command_via_trader(env):
    env["feed"](Role.TRADER, "/reconcile")
    (text,) = env["by"](Role.REPORTER)
    assert text == "✅ Сверка: позиции в Alpaca совпадают с учётом."   # no trades, no broker


@pytest.mark.parametrize("text,period", [
    ("week", "week"), ("за неделю", "week"), ("all", "all"), ("за всё время", "all"),
    ("", "day"), ("day", "day"), (None, "day"),
])
def test_period_from_text(text, period):
    assert reporter_bot.period_from_text(text) == period


def test_reconcile_typo_alias(env):
    env["feed"](Role.TRADER, "/reconcil")
    assert env["by"](Role.REPORTER) == ["✅ Сверка: позиции в Alpaca совпадают с учётом."]


def test_command_menus_are_valid():
    import re
    from app.bots.commands import BOT_COMMANDS
    for role, cmds in BOT_COMMANDS.items():
        for c, d in cmds:
            assert re.fullmatch(r"[a-z0-9_]{1,32}", c) and 3 <= len(d) <= 256
