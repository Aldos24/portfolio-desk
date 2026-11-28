"""Phase 6: risk engine. Expected numbers are computed by hand in comments. No network."""
from __future__ import annotations

import asyncio
import json
import random
from datetime import date, timedelta
from decimal import Decimal as D

import httpx
import numpy as np
import pytest

from app.adapters.edgar import SecClient, SecUnavailable
from app.core.parser.schemas import PlaceOrder
from app.core.roles import Role
from app.db.models import Price, init_db, make_session_factory
from app.services import ledger
from app.services.risk import (
    DEFAULT_LIMITS,
    LimitRule,
    OrderImpact,
    PortfolioState,
    RiskService,
    build_report,
    effective_limits,
    historical_var_cvar,
    max_drawdown,
    portfolio_values,
    pre_trade_check,
    report_text,
    sector_weights,
    simple_returns,
    simulate,
)
from app.services.sectors import UNKNOWN, sector_for_sic
from app.services.trading import TradingService
from tests.fakes import FakeBroker
from tests.test_bots import USERNAMES, env, private  # noqa: F401  (pytest fixture)
from tests.test_orders import ALICE, Harness

TECH = {"AAPL": "Технологии", "MSFT": "Технологии", "NVDA": "Технологии", "XOM": "Энергетика"}


# --- VaR / CVaR on synthetic series with a known quantile -------------------------

def test_var_cvar_uniform_grid_250():
    # returns r_i = (i - 125)/1000, i = 0..249  -> from -0.125 to +0.124, shuffled
    # n = 250, k = ceil(250 * 0.05) = ceil(12.5) = 13
    # VaR = -(13th worst) = -r_12 = -(12-125)/1000 = 0.113
    # CVaR = -mean(r_0..r_12) = -((0+...+12)/13 - 125)/1000 = -(6 - 125)/1000 = 0.119
    r = [(i - 125) / 1000 for i in range(250)]
    random.Random(1).shuffle(r)
    var, cvar = historical_var_cvar(r)
    assert var == pytest.approx(0.113)
    assert cvar == pytest.approx(0.119)


def test_var_cvar_five_tail_losses_in_100():
    # 100 returns: five losses -10%,-8%,-6%,-4%,-2% and 95 zeros; k = ceil(100*0.05) = 5
    # VaR = 0.02 (5th worst); CVaR = (0.10+0.08+0.06+0.04+0.02)/5 = 0.30/5 = 0.06
    r = [-0.10, -0.08, -0.06, -0.04, -0.02] + [0.0] * 95
    var, cvar = historical_var_cvar(r)
    assert var == pytest.approx(0.02)
    assert cvar == pytest.approx(0.06)


def test_var_normal_matches_theoretical_quantile():
    # N(0, 1%): 5% quantile = -1.6449 * 0.01; CVaR = phi(1.6449)/0.05 * 0.01 = 2.0627 * 0.01
    r = np.random.default_rng(42).normal(0, 0.01, 200_000)
    var, cvar = historical_var_cvar(r)
    assert var == pytest.approx(0.016449, rel=0.02)
    assert cvar == pytest.approx(0.020627, rel=0.02)


def test_var_requires_data():
    with pytest.raises(ValueError):
        historical_var_cvar([])


def test_max_drawdown():
    # values 100,120,90,130,104: peaks 100,120,120,130,130
    # drawdowns 0, 0, 1-90/120 = 0.25, 0, 1-104/130 = 0.2 -> max 0.25
    assert max_drawdown([100, 120, 90, 130, 104]) == pytest.approx(0.25)
    assert max_drawdown([1, 2, 3]) == 0


def test_portfolio_values_and_returns():
    # 2 AAPL + 1 MSFT + cash 100
    # d1: 2*10 + 1*20 + 100 = 140; d2: 2*11 + 1*19 + 100 = 141; d3 (MSFT missing) skipped
    # return d1->d2 = 141/140 - 1 = 0.0071428...
    d1, d2, d3 = date(2026, 1, 2), date(2026, 1, 5), date(2026, 1, 6)
    closes = {"AAPL": {d1: 10, d2: 11, d3: 12}, "MSFT": {d1: 20, d2: 19}}
    v = portfolio_values(closes, {"AAPL": D("2"), "MSFT": D("1")}, D("100"))
    assert v == [140, 141]
    assert simple_returns(v) == pytest.approx([1 / 140])


# --- weights, sectors -------------------------------------------------------------

def state(cash="7000", **holdings) -> PortfolioState:
    # every price is 100 for simple arithmetic
    return PortfolioState({k: D(v) for k, v in holdings.items()},
                          {k: D("100") for k in holdings}, D(cash))


def test_weights_and_sectors():
    # AAPL 10*100 = 1000, MSFT 20*100 = 2000, XOM 10*100 = 1000, cash 6000 -> total 10000
    s = state(cash="6000", AAPL="10", MSFT="20", XOM="10")
    w = s.weights()
    assert s.value == D("10000")
    assert w == {"AAPL": D("0.1"), "MSFT": D("0.2"), "XOM": D("0.1")}
    assert sector_weights(w, TECH) == {"Технологии": D("0.3"), "Энергетика": D("0.1")}


def test_simulate_buy_and_sell_moves_cash():
    s = state(AAPL="10")                    # 1000 in AAPL + 7000 cash
    after = simulate(s, OrderImpact("AAPL", "buy", D("100"), qty=D("5")))
    assert after.holdings["AAPL"] == D("15") and after.cash == D("6500")
    after = simulate(s, OrderImpact("AAPL", "sell", D("100"), notional=D("300")))
    assert after.holdings["AAPL"] == D("7") and after.cash == D("7300")


# --- limits -----------------------------------------------------------------------

def test_default_limits_and_override():
    assert [r.describe() for r in DEFAULT_LIMITS] == [
        "вес одной бумаги: 25.0% (мягкий)", "вес одной бумаги: 35.0% (жёсткий)",
        "вес сектора: 50.0% (мягкий)"]
    eff = effective_limits([LimitRule("position_weight", D("0.30"), False)])
    assert [r.value for r in eff] == [D("0.30"), D("0.35"), D("0.50")]


def test_pretrade_ok_when_within_limits():
    # AAPL 1000 + MSFT 2000 + cash 7000 = 10000; buy 10 AAPL -> AAPL 2000 = 20% < 25%
    d = pre_trade_check(state(AAPL="10", MSFT="20"),
                        OrderImpact("AAPL", "buy", D("100"), qty=D("10")), sector_of=TECH)
    assert d.ok and d.warnings == ()


def test_pretrade_soft_limit_warns():
    # buy 20 AAPL -> AAPL 30*100 = 3000 / 10000 = 30% > 25% soft (< 35% hard)
    # tech sector = (3000 + 2000)/10000 = 50% -> not > 50%
    d = pre_trade_check(state(AAPL="10", MSFT="20"),
                        OrderImpact("AAPL", "buy", D("100"), qty=D("20")), sector_of=TECH)
    assert d.ok
    assert d.warnings == ("Риск: AAPL: вес после сделки 30.0% > мягкий лимит 25.0%",)


def test_pretrade_hard_limit_blocks():
    # buy 30 AAPL -> AAPL 4000/10000 = 40% > 35% hard -> blocked
    # tech sector (4000+2000)/10000 = 60% > 50% soft -> extra warning
    d = pre_trade_check(state(AAPL="10", MSFT="20"),
                        OrderImpact("AAPL", "buy", D("100"), qty=D("30")), sector_of=TECH)
    assert not d.ok
    assert d.reasons == ("Риск-лимит: AAPL: вес после сделки 40.0% > жёсткий лимит 35.0%",)
    assert d.warnings == ("сектор Технологии: вес после сделки 60.0% > мягкий лимит 50.0%",)


def test_pretrade_notional_order():
    # buy $3000 of AAPL at 100 -> +30 shares -> same as previous test: blocked
    d = pre_trade_check(state(AAPL="10", MSFT="20"),
                        OrderImpact("AAPL", "buy", D("100"), notional=D("3000")), sector_of=TECH)
    assert not d.ok


def test_pretrade_sector_soft_only():
    # NVDA 25*100 = 2500 -> 25% (= limit, not above); tech = (1000+2000+2500)/10000 = 55% > 50%
    d = pre_trade_check(state(AAPL="10", MSFT="20"),
                        OrderImpact("NVDA", "buy", D("100"), qty=D("25")), sector_of=TECH)
    assert d.ok
    assert d.warnings == ("Риск: сектор Технологии: вес после сделки 55.0% > мягкий лимит 50.0%",)


def test_selling_concentrated_position_is_not_blocked():
    # AAPL 50*100 = 5000 / 10000 = 50% already above hard 35%; selling 10 -> 40%: decreasing
    d = pre_trade_check(state(cash="3000", AAPL="50", MSFT="20"),
                        OrderImpact("AAPL", "sell", D("100"), qty=D("10")), sector_of=TECH)
    assert d.ok and d.warnings == ()


def test_custom_user_limit_is_used():
    # user lowers hard limit to 20%: buying 15 AAPL -> 2500/10000 = 25% > 20% hard
    limits = effective_limits([LimitRule("position_weight", D("0.20"), True)])
    d = pre_trade_check(state(AAPL="10", MSFT="20"),
                        OrderImpact("AAPL", "buy", D("100"), qty=D("15")), limits, TECH)
    assert not d.ok and "жёсткий лимит 20.0%" in d.reasons[0]


def test_pretrade_without_portfolio_is_ok():
    assert pre_trade_check(None, None).ok


# --- report -----------------------------------------------------------------------

def synthetic_closes(symbols, days=260, start=date(2025, 6, 1)):
    rng = np.random.default_rng(7)
    out = {}
    for s in symbols:
        p, series = 100.0, {}
        for i in range(days):
            p *= 1 + rng.normal(0, 0.01)
            series[start + timedelta(days=i)] = p
        out[s] = series
    return out


def test_report_metrics():
    closes = synthetic_closes(["AAPL", "XOM"])
    st = PortfolioState({"AAPL": D("10"), "XOM": D("10")},
                        {s: D(str(round(max(closes[s].items())[1], 2))) for s in closes}, D("0"))
    rep = build_report(st, closes, list(DEFAULT_LIMITS), TECH)
    assert rep.n_returns == 250            # last 251 values -> 250 returns
    assert 0 < rep.var < rep.cvar < 0.1
    assert 0 < rep.max_dd < 1
    text = report_text(rep)
    assert "VaR 95% 1д" in text and "CVaR" in text and "Макс. просадка" in text
    # each stock ~50% > 35% hard -> breaches listed
    assert "⛔" in text


def test_report_short_history():
    closes = synthetic_closes(["AAPL"], days=10)
    st = PortfolioState({"AAPL": D("1")}, {"AAPL": D("100")}, D("1000"))
    rep = build_report(st, closes, list(DEFAULT_LIMITS), TECH)
    assert rep.var is None and "Мало истории" in rep.notes[0]


# --- service: DB, price cache, pre-trade through TradingService -----------------------

@pytest.fixture
def sf():
    engine = init_db("sqlite://")
    yield make_session_factory(engine)
    engine.dispose()


def add_manual(sf, sym, qty, price):
    with sf() as s:
        ledger.record_trade(s, ALICE.id, ledger.TradeInput("buy", sym, D(qty), D(price)),
                            source="manual")
        s.commit()


def test_service_limits_override_per_user(sf):
    svc = RiskService(sf)
    svc.set_limit(ALICE.id, "position_weight", D("0.30"), False)
    svc.set_limit(ALICE.id, "position_weight", D("0.28"), False)   # update, not duplicate
    assert [r.value for r in svc.get_limits(ALICE.id)] == [D("0.28"), D("0.35"), D("0.50")]
    assert [r.value for r in svc.get_limits(999)] == [D("0.25"), D("0.35"), D("0.50")]


def test_price_cache_fetches_once(sf):
    today = date(2026, 11, 27)
    bars = [(today - timedelta(days=i), D("100") + i) for i in range(380, -1, -1)]
    broker = FakeBroker(closes={"AAPL": bars})
    svc = RiskService(sf, lambda tg: broker, today=lambda: today)
    c1 = svc.closes(["AAPL"], broker)
    c2 = svc.closes(["AAPL"], broker)
    assert broker.bars_calls == [["AAPL"]]          # second call served from the prices table
    assert c1 == c2 and c1["AAPL"][today] == 100.0
    with sf() as s:
        assert s.get(Price, ("AAPL", today)).close == D("100")


def test_trading_pretrade_blocked_by_hard_limit(sf):
    # ledger: AAPL 10 @100, MSFT 20 @100; Alpaca cash 7000 -> total 10000
    add_manual(sf, "AAPL", "10", "100")
    add_manual(sf, "MSFT", "20", "100")
    broker = FakeBroker(cash="7000", bid="100", ask="100")
    svc = RiskService(sf, lambda tg: broker, lambda s: TECH.get(s, UNKNOWN))
    trading = TradingService(sf, lambda tg: broker, None, risk_service=svc)
    r = trading.pre_trade(ALICE.id, PlaceOrder(side="buy", symbol="AAPL", qty=D("30")))
    assert not r.ok
    assert "Риск-лимит: AAPL: вес после сделки 40.0% > жёсткий лимит 35.0%" in r.problems


def test_bot_blocks_order_before_sending():
    async def scenario():
        h = Harness(FakeBroker(cash="7000", bid="100", ask="100"), risk_service="auto")
        await h.say("купил 10 AAPL по 100")
        await h.say("купил 20 MSFT по 100")
        await h.say("купи 30 AAPL")
        msg = h.texts()[-1]
        assert "⛔ Ордер не отправлен" in msg and "жёсткий лимит 35.0%" in msg
        assert h.last_keyboard() is None and h.broker.submitted == [] and h.orders() == []

        await h.say("купи 20 AAPL")   # 30% -> soft: confirmation with a warning
        msg = h.texts()[-1]
        assert "⚠️ Риск: AAPL: вес после сделки 30.0% > мягкий лимит 25.0%" in msg
        assert "мягкий лимит превышен" in msg and h.last_keyboard() is not None
        h.engine.dispose()
    asyncio.run(scenario())


def test_post_trade_message_thresholds(sf):
    svc = RiskService(sf)
    add_manual(sf, "AAPL", "10", "100")
    first = svc.post_trade_message(ALICE.id)
    assert first and "Риск-сводка" in first         # 100% in one stock -> breach
    svc2 = RiskService(sf)
    svc2._last[ALICE.id] = (None, {"AAPL": D("1")})
    svc2.get_limits = lambda tg: [LimitRule("position_weight", D("1"), True)]  # no breach
    assert svc2.post_trade_message(ALICE.id) is None   # nothing changed -> silent


# --- SEC / sectors ----------------------------------------------------------------

@pytest.mark.parametrize("sic,sector", [
    (7372, "Технологии"), (3674, "Технологии"), (3571, "Технологии"),
    (2834, "Здравоохранение"), (6021, "Финансы"), (6798, "Недвижимость"),
    (1311, "Энергетика"), (4911, "Коммунальные услуги"), (4813, "Коммуникации"),
    (3711, "Потребительский (цикл.)"), (5331, "Потребительский (цикл.)"),
    (3720, "Промышленность"), (None, UNKNOWN),
])
def test_sic_to_sector(sic, sector):
    assert sector_for_sic(sic) == sector


def test_sec_client_with_mock_transport(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        assert request.headers["User-Agent"] == "Test Student test@example.com"
        if request.url.path.endswith("company_tickers.json"):
            return httpx.Response(200, json={"0": {"cik_str": 789019, "ticker": "MSFT",
                                                   "title": "MICROSOFT"}})
        if "CIK0000789019" in request.url.path:
            return httpx.Response(200, json={"sic": "7372",
                                             "sicDescription": "Services-Prepackaged Software"})
        return httpx.Response(404)

    http = httpx.Client(transport=httpx.MockTransport(handler),
                        headers={"User-Agent": "Test Student test@example.com"})
    sec = SecClient("Test Student test@example.com", cache_dir=tmp_path, http=http)
    assert sec.sic_for("MSFT") == (7372, "Services-Prepackaged Software")
    assert sec.sic_for("ZZZZ") == (None, None)
    n = len(calls)
    sec2 = SecClient("Test Student test@example.com", cache_dir=tmp_path, http=http)
    assert sec2.sic_for("MSFT")[0] == 7372 and len(calls) == n    # disk cache
    assert json.loads((tmp_path / "sec_sic.json").read_text(encoding="utf-8"))["MSFT"][0] == 7372

    with pytest.raises(SecUnavailable):
        SecClient(None, cache_dir=tmp_path / "x").sic_for("AAPL")


# --- Risk bot -----------------------------------------------------------------------

def test_limits_and_setlimit_via_trader_answered_by_risk(env):
    env["feed"](Role.TRADER, "/limits")
    env["feed"](Role.TRADER, "/setlimit на бумагу 30% жёсткий")
    env["feed"](Role.TRADER, "/limits")
    a, b, c = env["by"](Role.RISK)
    assert a.startswith("🛡 Лимиты:") and "вес одной бумаги: 35.0% (жёсткий)" in a
    assert b == "🛡 Лимит обновлён: вес одной бумаги: 30.0% (жёсткий)"
    assert "вес одной бумаги: 30.0% (жёсткий)" in c
    assert env["by"](Role.TRADER) == []


def test_plain_limits_not_answered_twice_by_risk(env):
    env["feed"](Role.RISK, "/limits")                          # plain: Trader handles it
    env["feed"](Role.RISK, f"/limits@{USERNAMES[Role.RISK]}")   # addressed: Risk answers
    assert len(env["by"](Role.RISK)) == 1


def test_risk_report_on_mention_and_post_trade(env):
    env["feed"](Role.TRADER, f"@{USERNAMES[Role.RISK]} отчёт")
    (rep,) = env["by"](Role.RISK)
    assert rep.startswith("🛡 Риск-сводка") and "Позиций нет" in rep

    env["feed"](Role.TRADER, "купил 10 AAPL по 190")             # manual trade -> order_filled
    post = env["by"](Role.RISK)[-1]
    assert post.startswith("После сделки по AAPL:") and "⛔" in post   # 100% in one stock

    env["feed"](Role.TRADER, f"@{USERNAMES[Role.RISK]} привет")
    assert env["by"](Role.RISK)[-1].startswith("🛡 Я Риск-менеджер")


def test_hard_limit_still_checked_when_market_closed(sf):
    # no live quote (weekend): est price must come from the last daily close
    from datetime import date, timedelta
    add_manual(sf, "AAPL", "10", "100")
    add_manual(sf, "MSFT", "20", "100")
    today = date(2026, 11, 28)
    bars = [(today - timedelta(days=i), D("100")) for i in range(1, 400)]
    broker = FakeBroker(cash="7000", bid=None, ask=None, closes={"AAPL": bars, "MSFT": bars})
    svc = RiskService(sf, lambda tg: broker, lambda s: TECH.get(s, UNKNOWN), today=lambda: today)
    trading = TradingService(sf, lambda tg: broker, None, risk_service=svc)
    r = trading.pre_trade(ALICE.id, PlaceOrder(side="buy", symbol="AAPL", notional=D("3000")))
    # 3000 / 100 = 30 shares -> AAPL (10+30)*100 / 10000 = 40% > 35% hard
    assert not r.ok and r.est_price == D("100")
    assert any("последнему закрытию $100.00" in w for w in r.warnings)
    assert "Риск-лимит: AAPL: вес после сделки 40.0% > жёсткий лимит 35.0%" in r.problems
