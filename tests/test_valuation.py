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
    implied_growth,
    run_dcf,
    sanity_checks,
    sensitivity,
    valuation_text,
)

FIX = Path(__file__).parent / "fixtures"
CENT = D("0.01")

# Hand example (all in $):
#   revenue0 = 1000, EBIT margin 30%, tax 20%, D&A 5%, capex 6%, NWC 10% of revenue (history),
#   growth 10% -> g 2.5% linearly: g_i = 0.10 - 0.075 * i/5 = 8.5%, 7%, 5.5%, 4%, 2.5%
#   WACC 9% (override), RONIC 15%, cash 100, debt 300, shares 10
#   NOPAT_i = R_i * 0.30 * 0.8 = 0.24 R_i
#   Year 1 reinvestment from history: RR1 = (capex - D&A + ΔNWC)/NOPAT
#       = (65.1 - 54.25 + 8.5) / 260.4 = 19.35 / 260.4 = 0.074309
#   Steady state: RR5 = g / RONIC = 0.025 / 0.15 = 0.166667; linear in between (step 0.023089)
#   FCFF_i = NOPAT_i * (1 - RR_i):
#   R1 = 1085        NOPAT 260.4       RR 0.074309  F1 = 241.05      PV = 241.05/1.09   = 221.146789
#   R2 = 1160.95     NOPAT 278.628     RR 0.097398  F2 = 251.490125  PV /1.09^2         = 211.674207
#   R3 = 1224.80225  NOPAT 293.95254   RR 0.120488  F3 = 258.534871  PV /1.09^3         = 199.636357
#   R4 = 1273.79434  NOPAT 305.710642  RR 0.143577  F4 = 261.817567  PV /1.09^4         = 185.478165
#   R5 = 1305.639198 NOPAT 313.353408  RR 0.166667  F5 = 261.127840  PV /1.09^5         = 169.715179
#   ΣPV = 987.650696
#   TV = NOPAT5 * 1.025 * (1 - 0.166667) / (0.09 - 0.025) = 313.353408 * 0.854167 / 0.065
#      = 4117.785164; PV(TV) = 4117.785164 / 1.09^5 = 2676.277820
#   EV = 987.650696 + 2676.277820 = 3663.928517
#   equity = EV - (300 - 100) = 3463.928517; price = 346.392852 -> $346.39
#   TV share = 2676.28 / 3663.93 = 73.04%; EV/EBITDA = 3663.93 / (300 + 50) = 10.47x
#   Year 1 FCFF equals the textbook identity with historical percentages:
#   EBIT(1-t) + D&A - capex - ΔNWC = 260.4 + 54.25 - 65.1 - 8.5 = 241.05
A = Assumptions(revenue_growth=D("0.10"), terminal_growth=D("0.025"), ebit_margin=D("0.30"),
                tax_rate=D("0.20"), da_pct=D("0.05"), capex_pct=D("0.06"), nwc_pct=D("0.10"),
                rf=D("0.043"), erp=D("0.045"), beta=D("1"), cost_of_debt=D("0.058"),
                equity_weight=D("1"), wacc_override=D("0.09"), ronic=D("0.15"))
BASE = BaseYear(year=2025, revenue=D("1000"), ebit=D("300"), da=D("50"), cash=D("100"),
                debt=D("300"), shares=D("10"), nwc=D("100"))


def test_dcf_hand_example_to_the_cent():
    r = run_dcf(A, BASE)
    assert [f.growth for f in r.forecast] == [D("0.085"), D("0.07"), D("0.055"), D("0.04"),
                                             D("0.025")]
    f1 = r.forecast[0]
    assert f1.fcff == D("241.05")
    assert f1.nopat + f1.da - f1.capex - f1.d_nwc == f1.fcff       # FCFF identity holds
    assert f1.capex == D("65.1")                                   # = 6% of revenue in year 1
    assert f1.reinvestment.quantize(D("0.000001")) == D("0.074309")
    assert r.forecast[-1].reinvestment.quantize(D("0.000001")) == D("0.166667")
    assert [f.fcff.quantize(D("0.000001")) for f in r.forecast[1:]] == [
        D("251.490125"), D("258.534871"), D("261.817567"), D("261.127840")]
    assert r.tv.quantize(D("0.000001")) == D("4117.785164")
    assert r.ev.quantize(D("0.000001")) == D("3663.928517")
    assert r.equity.quantize(D("0.000001")) == D("3463.928517")
    assert r.price.quantize(CENT) == D("346.39")
    assert r.tv_share.quantize(D("0.0001")) == D("0.7304")
    assert r.ev_ebitda.quantize(D("0.01")) == D("10.47")
    assert r.meaningful and r.warnings == []


def test_ronic_equal_wacc_means_growth_adds_no_value():
    # with RONIC = WACC the terminal value equals NOPAT6 / WACC whatever g is:
    # TV = NOPAT5 (1+g)(1 - g/W)/(W - g) = NOPAT5 (1+g) / W
    a = replace(A, ronic=None)
    r = run_dcf(a, BASE)
    assert r.ronic == D("0.09")
    expected = r.forecast[-1].nopat * D("1.025") / D("0.09")
    assert abs(r.tv - expected) < D("0.000001")


def test_ronic_not_above_g_is_an_error():
    with pytest.raises(ValuationError):
        run_dcf(replace(A, ronic=D("0.02")), BASE)


def test_capex_boom_does_not_give_negative_value_forever():
    # an Oracle-like profile: capex 44% of revenue vs D&A 12% (history) -> RR1 > 100%
    boom = replace(A, ebit_margin=D("0.30"), tax_rate=D("0.30"), da_pct=D("0.12"),
                   capex_pct=D("0.44"), nwc_pct=D("-0.37"), ronic=None)
    r = run_dcf(boom, BASE)
    assert r.forecast[0].fcff < 0                     # the boom year is still negative
    assert r.forecast[-1].fcff > 0 and r.tv > 0       # steady state is consistent with growth
    assert any("инвестиционный бум" in w for w in r.warnings)


def test_meaningless_result_is_not_shown_as_a_price():
    heavy_debt = replace(BASE, debt=D("100000"))
    r = run_dcf(A, heavy_debt)
    assert not r.meaningful and r.price < 0
    text = valuation_text("X", 1, r, D("10"), sensitivity(A, heavy_debt), {}, [], "")
    assert "Модель не даёт осмысленной цены" in text and "Целевая цена" not in text
    assert "долг" in text


def test_implied_growth_reverse_dcf():
    # find g0 so that the model price equals $400, then plug it back
    g0 = implied_growth(A, BASE, D("400"))
    assert g0 is not None and g0 > A.revenue_growth
    price = run_dcf(replace(A, revenue_growth=g0), BASE).price
    assert abs(price - D("400")) < D("0.05")
    assert implied_growth(A, BASE, D("1000000")) is None     # unreachable
    assert implied_growth(A, BASE, None) is None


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
    r = run_dcf(replace(A, wacc_override=D("0.07")), BASE)     # lower WACC -> more weight on TV
    assert r.tv_share > D("0.75")
    assert any("Терминальная стоимость" in w and "> 75%" in w for w in r.warnings)


def test_check_ev_ebitda_out_of_range():
    tiny = replace(BASE, ebit=D("10"), da=D("1"))               # EV / 11 -> ~372x
    assert any("EV/EBITDA" in w and "вне разумного диапазона 3–40x" in w
               for w in run_dcf(A, tiny).warnings)
    huge = replace(BASE, ebit=D("2000"), da=D("100"))           # EV / 2100 -> ~1.7x
    assert any("x вне разумного диапазона" in w and "EV/EBITDA 1." in w
               for w in run_dcf(A, huge).warnings)


def test_wacc_not_above_g_is_an_error():
    with pytest.raises(ValuationError):
        run_dcf(replace(A, wacc_override=D("0.02")), BASE)


def test_sensitivity_5x5():
    t = sensitivity(A, BASE)
    assert len(t) == 5 and all(len(row) == 5 for row in t)
    assert t[2][2].quantize(CENT) == D("346.39")                # centre = base case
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
    # the fixture has no total assets -> no ROIC -> RONIC = WACC
    assert a.ronic is None and len(notes) == 1 and notes[0].startswith("ROIC неизвестен")


def test_ronic_from_historical_roic():
    f = normalize(json.loads((FIX / "companyfacts_alpha.json").read_text(encoding="utf-8")),
                  "ALPHA")
    for y in f.years:
        f.rows["total_assets"][y] = D("600e9")
    a, _, notes = default_assumptions(f, rf=D("0.043"), beta=D("1"), price=D("400"))
    # IC_y = 600 - cash - CL (bn): 2023: 600-34-104 = 462; 2024: 600-18-125 = 457;
    #   2025: 600-30-141 = 429; NOPAT = EBIT * (1 - 0.175549): 72.552, 89.865, 105.530
    # ROIC = mean(0.157038, 0.196641, 0.245991) = 0.199890 (inside WACC..25%)
    assert a.ronic.quantize(D("0.0001")) == D("0.1999")
    assert notes == []
    for y in f.years:
        f.rows["total_assets"][y] = D("300e9")          # tiny capital -> ROIC above 25%
    a, _, notes = default_assumptions(f, rf=D("0.043"), beta=D("1"), price=D("400"))
    assert a.ronic == D("0.25") and "ограничен до RONIC 25.0%" in notes[0]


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
    # 346.39 / 350 - 1 = -1.03%
    assert "$346.39" in exp and "ниже текущей цены $350.00 на 1.0%" in exp
    text = valuation_text("TEST", 2, r, D("350"), sensitivity(A, BASE), {"wacc": D("0.09")},
                          [], exp)
    assert "Целевая цена: <b>$346.39</b>" in text
    assert "апсайд <b>-1.0%</b>" in text and "WACC 9.00% ✏️" in text
    assert "= g / RONIC 15.0%" in text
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
