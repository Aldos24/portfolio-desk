"""Phase 9: DCF engine, sanity checks, sensitivity, versions, Analyst bot. No network."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path

import pytest
from sqlalchemy import select

from app.bots import analyst as analyst_bot
from app.core.parser.llm import numbers_preserved
from app.core.parser.schemas import SetAssumption, ValueCompany
from app.core.roles import Role
from app.db.models import Valuation, init_db, make_session_factory
from app.services.fundamentals import BetaEstimate, ValuationInputs, normalize
from app.services.valuation import (
    Assumptions,
    BaseYear,
    ValuationError,
    ValuationService,
    default_assumptions,
    explanation,
    run_dcf,
    sanity_checks,
    sensitivity,
    valuation_text,
)

FIX = Path(__file__).parent / "fixtures"
CENT = D("0.01")

# Hand example (all in $):
#   revenue0 = 1000, EBIT margin 30%, tax 20%, D&A 5%, capex 6%, NWC 10% of revenue,
#   growth 10% -> g 2.5% linearly: g_i = 0.10 - 0.075 * i/5 = 8.5%, 7%, 5.5%, 4%, 2.5%
#   WACC 9% (override), cash 100, debt 300, shares 10
#   FCFF_i = R_i * (0.30*0.8 + 0.05 - 0.06) - 0.10 * (R_i - R_{i-1}) = 0.23 R_i - 0.1 ΔR
#   R1 = 1085            F1 = 249.55 - 8.5             = 241.05      PV = 241.05/1.09    = 221.146789
#   R2 = 1160.95         F2 = 267.0185 - 7.595         = 259.4235    PV /1.09^2          = 218.351570
#   R3 = 1224.80225      F3 = 281.704518 - 6.385225    = 275.319292  PV /1.09^3          = 212.597009
#   R4 = 1273.79434      F4 = 292.972698 - 4.899209    = 288.073489  PV /1.09^4          = 204.078522
#   R5 = 1305.639198     F5 = 300.297016 - 3.184486    = 297.112530  PV /1.09^5          = 193.102758
#   ΣPV = 1049.276649
#   TV = 297.112530 * 1.025 / (0.09 - 0.025) = 4685.236047; PV(TV) = 4685.236047/1.09^5 = 3045.081959
#   EV = 1049.276649 + 3045.081959 = 4094.358608
#   equity = EV - (300 - 100) = 3894.358608; price = 389.435861 -> $389.44
#   TV share = 3045.08/4094.36 = 74.37%; EV/EBITDA = 4094.36 / (300 + 50) = 11.70x
A = Assumptions(revenue_growth=D("0.10"), terminal_growth=D("0.025"), ebit_margin=D("0.30"),
                tax_rate=D("0.20"), da_pct=D("0.05"), capex_pct=D("0.06"), nwc_pct=D("0.10"),
                rf=D("0.043"), erp=D("0.045"), beta=D("1"), cost_of_debt=D("0.058"),
                equity_weight=D("1"), wacc_override=D("0.09"))
BASE = BaseYear(year=2025, revenue=D("1000"), ebit=D("300"), da=D("50"), cash=D("100"),
                debt=D("300"), shares=D("10"), nwc=D("100"))


def test_dcf_hand_example_to_the_cent():
    r = run_dcf(A, BASE)
    assert [f.growth for f in r.forecast] == [D("0.085"), D("0.07"), D("0.055"), D("0.04"),
                                             D("0.025")]
    assert r.forecast[0].fcff == D("241.05")
    assert r.forecast[1].fcff == D("259.4235")
    assert [f.fcff.quantize(D("0.000001")) for f in r.forecast[2:]] == [
        D("275.319292"), D("288.073489"), D("297.112530")]
    assert r.tv.quantize(D("0.000001")) == D("4685.236047")
    assert r.ev.quantize(D("0.000001")) == D("4094.358608")
    assert r.equity.quantize(D("0.000001")) == D("3894.358608")
    assert r.price.quantize(CENT) == D("389.44")
    assert r.tv_share.quantize(D("0.0001")) == D("0.7437")
    assert r.ev_ebitda.quantize(D("0.01")) == D("11.70")
    assert r.warnings == []          # g 2.5% < rf 4.3%, spread 6.5 p.p., TV 74% < 75%, 11.7x


def test_wacc_from_capm_and_market_weights():
    # Re = 4.3% + 1.2 * 4.5% = 9.7%; Rd after tax = 5.8% * (1 - 0.2) = 4.64%
    # WACC = 0.8 * 9.7% + 0.2 * 4.64% = 7.76% + 0.928% = 8.688%
    a = replace(A, wacc_override=None, beta=D("1.2"), equity_weight=D("0.8"))
    assert a.cost_of_equity == D("0.097")
    assert a.wacc == D("0.08688")


# --- sanity checks -------------------------------------------------------------------

def test_check_g_above_rf():
    r = run_dcf(replace(A, terminal_growth=D("0.05"), wacc_override=D("0.10")), BASE)
    assert any(w.startswith("g 5.00% ≥ безрисковой ставки 4.30%") for w in r.warnings)


def test_check_wacc_minus_g_below_2pp():
    r = run_dcf(replace(A, wacc_override=D("0.04"), terminal_growth=D("0.025")), BASE)
    assert any("WACC − g = 1.50% < 2 п.п." in w for w in r.warnings)


def test_check_tv_share_above_75pct():
    r = run_dcf(replace(A, wacc_override=D("0.08")), BASE)     # lower WACC -> more weight on TV
    assert r.tv_share > D("0.75")
    assert any("Терминальная стоимость" in w and "> 75%" in w for w in r.warnings)


def test_check_ev_ebitda_out_of_range():
    tiny = replace(BASE, ebit=D("10"), da=D("1"))               # EV / 11 -> ~372x
    assert any("EV/EBITDA" in w and "вне разумного диапазона 3–40x" in w
               for w in run_dcf(A, tiny).warnings)
    huge = replace(BASE, ebit=D("2000"), da=D("100"))           # EV / 2100 -> ~1.9x
    assert any("1.9x вне" in w for w in run_dcf(A, huge).warnings)


def test_wacc_not_above_g_is_an_error():
    with pytest.raises(ValuationError):
        run_dcf(replace(A, wacc_override=D("0.02")), BASE)


def test_sensitivity_5x5():
    t = sensitivity(A, BASE)
    assert len(t) == 5 and all(len(row) == 5 for row in t)
    assert t[2][2].quantize(CENT) == D("389.44")                # centre = base case
    assert t[0][4] > t[2][2] > t[4][0]                          # lower WACC / higher g -> higher price
    assert all(t[i][2] > t[i + 1][2] for i in range(4))


# --- defaults from history ----------------------------------------------------------

def test_default_assumptions_from_fixture():
    f = normalize(json.loads((FIX / "companyfacts_alpha.json").read_text(encoding="utf-8")),
                  "ALPHA")
    a, base, notes = default_assumptions(f, rf=D("0.043"), beta=D("1.1"), price=D("400"))
    # CAGR 3y = (281/198)^(1/3) - 1 = 1.419192^(1/3) - 1 = exp(0.350087/3) - 1 = 12.3778%
    assert a.revenue_growth == D("0.123778")
    # margin = mean(88/212, 109/246, 128/281) = mean(0.415094, 0.443089, 0.455516) = 0.437900
    assert a.ebit_margin == D("0.437900")
    # tax = (16+19+21)/(89+107+123) = 56/319 = 17.55% (inside 10-30%)
    assert a.tax_rate == D("0.175549")
    assert base.year == 2025 and base.revenue == D("281e9") and base.shares == D("7465000000")
    # equity weight = 400*7.465bn / (2986bn + 43bn debt) = 0.985804
    assert a.equity_weight == D("0.985804")
    assert notes == []


def test_tax_rate_clipped():
    f = normalize(json.loads((FIX / "companyfacts_alpha.json").read_text(encoding="utf-8")),
                  "ALPHA")
    for y in f.years:
        f.rows["tax_expense"][y] = f.rows["pretax_income"][y] * D("0.02")   # 2% effective
    a, _, notes = default_assumptions(f, rf=D("0.043"), beta=None, price=None)
    assert a.tax_rate == D("0.10")
    assert any("ограничена до 10%" in n for n in notes)
    assert any("Бета неизвестна" in n for n in notes) and any("100% капитал" in n for n in notes)


# --- text -----------------------------------------------------------------------------

def test_valuation_text_and_explanation():
    r = run_dcf(A, BASE)
    exp = explanation("TEST", r, D("350"))
    assert "$389.44" in exp and "выше текущей цены $350.00 на 11.3%" in exp
    text = valuation_text("TEST", 2, r, D("350"), sensitivity(A, BASE), {"wacc": D("0.09")},
                          [], exp)
    assert "Целевая цена: <b>$389.44</b>" in text
    assert "апсайд <b>+11.3%</b>" in text and "WACC 9.00% ✏️" in text
    assert "<pre>" in text and "Чувствительность" in text


def test_llm_paraphrase_guard():
    src = "Целевая цена $389.44, апсайд 11.3%."
    assert numbers_preserved(src, "Апсайд — 11.3%, целевая цена $389.44.")
    assert not numbers_preserved(src, "Целевая цена около $390, апсайд 11.3%.")   # changed number
    assert not numbers_preserved(src, "Целевая цена $389.44.")                      # lost number


# --- versions & bot ---------------------------------------------------------------------

class FakeData:
    """ValuationDataService stand-in built on the alpha fixture."""

    def __init__(self):
        self.f = normalize(json.loads((FIX / "companyfacts_alpha.json").read_text(
            encoding="utf-8")), "ALPHA")

    def inputs(self, tg_id, symbol):
        from datetime import date
        beta = BetaEstimate(1.0, 1.0, 104, date(2024, 11, 29), date(2026, 11, 27))
        return ValuationInputs(self.f, D("0.043"), "RF_FALLBACK", beta, D("400"))


@pytest.fixture
def svc():
    engine = init_db("sqlite://")
    yield ValuationService(make_session_factory(engine), FakeData())
    engine.dispose()


def test_versions_and_override(svc):
    v1 = svc.value(1, "ALPHA")
    assert v1.version == 1 and v1.overrides == {}
    v2 = svc.value(1, "ALPHA", ("wacc", D("0.09")))
    assert v2.version == 2 and v2.result.wacc == D("0.09")
    v3 = svc.value(1, "ALPHA")                         # keeps the user's override
    assert v3.version == 3 and v3.overrides == {"wacc": D("0.09")}
    assert v3.result.price == v2.result.price
    v4 = svc.value(1, "ALPHA", ("terminal_growth", D("0.02")))
    assert v4.overrides == {"wacc": D("0.09"), "terminal_growth": D("0.02")}
    assert v4.result.price < v3.result.price          # lower g -> lower value
    with svc.session_factory() as s:
        rows = s.scalars(select(Valuation).order_by(Valuation.version)).all()
    assert [r.version for r in rows] == [1, 2, 3, 4]
    assert json.loads(rows[1].assumptions_json)["overrides"] == {"wacc": "0.09"}
    assert D(json.loads(rows[1].result_json)["price"]) == v2.result.price
    assert svc.value(2, "ALPHA").version == 1          # versions are per user


class CaptureSpeaker:
    def __init__(self):
        self.msgs = []

    async def say(self, role, chat_id, text, **kw):
        self.msgs.append((role, text, kw.get("parse_mode")))


def test_analyst_handles_value_and_assumption(svc):
    sp = CaptureSpeaker()
    asyncio.run(analyst_bot.handle_intent(sp, svc, -100, 1, ValueCompany(symbol="ALPHA")))
    asyncio.run(analyst_bot.handle_intent(sp, svc, -100, 1,
                                          SetAssumption(symbol="ALPHA", key="wacc", value="9%")))
    roles = {r for r, _, _ in sp.msgs}
    assert roles == {Role.ANALYST}
    assert sp.msgs[0][1] == "⏳ Считаю DCF для ALPHA…"
    assert sp.msgs[1][1].startswith("📊 <b>DCF ALPHA</b> (версия 1") and sp.msgs[1][2] == "HTML"
    assert sp.msgs[2][1] == "⏳ ALPHA: WACC → 9.00%, пересчитываю…"
    assert "(версия 2" in sp.msgs[3][1] and "WACC 9.00% ✏️" in sp.msgs[3][1]


def test_analyst_refusal_message(svc):
    from app.services.fundamentals import FinancialCompanyError

    class Bank:
        def inputs(self, tg_id, symbol):
            raise FinancialCompanyError("JPM — финансовая компания (SIC 6021).")

    sp = CaptureSpeaker()
    bank = ValuationService(svc.session_factory, Bank())
    asyncio.run(analyst_bot.handle_intent(sp, bank, -100, 1, ValueCompany(symbol="JPM")))
    assert sp.msgs[-1][1] == "📊 JPM — финансовая компания (SIC 6021)."


def test_fill_reminder(svc):
    from app.core import events
    from app.core.events import EventBus

    bus, sp = EventBus(), CaptureSpeaker()
    analyst_bot.register_subscriptions(bus, sp, svc)
    asyncio.run(bus.publish(events.ORDER_FILLED, {"tg_id": 1, "chat_id": -100, "symbol": "ALPHA",
                                                  "price": D("400"), "source": "alpaca"}))
    assert sp.msgs == []                               # no valuation yet -> silent
    out = svc.value(1, "ALPHA")
    asyncio.run(bus.publish(events.ORDER_FILLED, {"tg_id": 1, "chat_id": -100, "symbol": "ALPHA",
                                                  "price": D("400"), "source": "alpaca"}))
    (_, text, _), = sp.msgs
    assert text.startswith("📊 Напоминание: по последней оценке ALPHA (версия 1")
    assert f"${float(out.result.price):,.2f}" in text and "Цена сделки $400.00" in text


def test_short_term_investments_in_net_debt_and_nwc():
    f = normalize(json.loads((FIX / "companyfacts_alpha.json").read_text(encoding="utf-8")),
                  "ALPHA")
    a0, b0, _ = default_assumptions(f, rf=D("0.043"), beta=D("1"), price=D("400"))
    for y in f.years:
        f.rows["short_term_investments"][y] = D("50e9")
    a1, b1, _ = default_assumptions(f, rf=D("0.043"), beta=D("1"), price=D("400"))
    # cash-like securities: +50bn to cash for net debt, -50bn from NWC
    assert b1.cash == b0.cash + D("50e9")
    assert b1.nwc == b0.nwc - D("50e9")
    assert a1.nwc_pct < a0.nwc_pct
    # missing only in the base year -> warning
    f.rows["short_term_investments"][f.years[-1]] = None
    _, _, notes = default_assumptions(f, rf=D("0.043"), beta=D("1"), price=D("400"))
    assert any("Краткосрочные инвестиции за 2025 не найдены" in n for n in notes)
