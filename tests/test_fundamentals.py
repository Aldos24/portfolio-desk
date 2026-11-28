"""Phase 8: EDGAR companyfacts normalization, refusals, beta, SEC client cache. No network.

Fixtures tests/fixtures/companyfacts_{alpha,beta}.json are trimmed companyfacts files with
synthetic numbers but the real SEC structure (10-K comparatives, restatements, quarterly
noise, tag switches over the years).
"""
from __future__ import annotations

import copy
import json
import os
import time
from datetime import date, timedelta
from decimal import Decimal as D
from pathlib import Path

import httpx
import numpy as np
import pytest

from app.adapters import edgar
from app.adapters.edgar import SecClient, SecUnavailable
from app.db.models import init_db, make_session_factory
from app.services.fundamentals import (
    KEY_METRICS,
    FinancialCompanyError,
    NoAnnualDataError,
    NotUSGAAPError,
    ValuationDataService,
    blume,
    estimate_beta,
    normalize,
    ols_beta,
    weekly_closes,
)
from app.services.risk import RiskService
from tests.fakes import FakeBroker

FIX = Path(__file__).parent / "fixtures"
B = D(10) ** 9


def load(name: str) -> dict:
    return json.loads((FIX / f"companyfacts_{name}.json").read_text(encoding="utf-8"))


# --- normalization -----------------------------------------------------------------

def test_alpha_five_years_no_gaps():
    f = normalize(load("alpha"), "ALPHA")
    assert f.years == [2021, 2022, 2023, 2024, 2025]          # last 5 of 2019..2025
    assert f.missing(KEY_METRICS) == [] and f.warnings == []
    assert f.rows["revenue"] == {2021: 168 * B, 2022: 198 * B, 2023: 212 * B,
                                 2024: 246 * B, 2025: 281 * B}
    assert f.value("operating_income") == 128 * B
    assert f.value("diluted_shares", 2021) == D("7608000000")
    assert f.period_end[2025] == date(2025, 6, 30)


def test_restated_value_latest_filing_wins():
    # FY2024 revenue was 245 in the FY2024 10-K and restated to 246 in the FY2025 10-K
    assert normalize(load("alpha"), "ALPHA").value("revenue", 2024) == 246 * B


def test_quarterly_and_10q_facts_are_ignored():
    # each 10-K also carries a 90-day breakdown (281/4) and there is a 10-Q (fp=Q1);
    # the annual value must be the full-year one
    assert normalize(load("alpha"), "ALPHA").value("revenue", 2025) == 281 * B


def test_revenue_tag_fallback_per_year():
    f = normalize(load("alpha"), "ALPHA")
    # until FY2021 the company used "Revenues", later the ASC 606 tag
    assert f.tags["revenue"][2021] == "Revenues"
    assert f.tags["revenue"][2022] == "RevenueFromContractWithCustomerExcludingAssessedTax"
    g = normalize(load("beta"), "BETA")
    assert g.tags["revenue"][2021] == "SalesRevenueNet" and g.value("revenue", 2021) == 365 * B
    assert g.tags["revenue"][2025] == "Revenues"


def test_total_debt_composites():
    # alpha: LongTermDebtNoncurrent + LongTermDebtCurrent; 2021: 50 + 8 = 58
    a = normalize(load("alpha"), "ALPHA")
    assert a.value("total_debt", 2021) == 58 * B
    assert a.tags["total_debt"][2021] == "LongTermDebtNoncurrent+LongTermDebtCurrent"
    # beta: LongTermDebt + CommercialPaper; 2025: 92 + 7 = 99
    b = normalize(load("beta"), "BETA")
    assert b.value("total_debt", 2025) == 99 * B
    assert b.tags["total_debt"][2025] == "LongTermDebt+CommercialPaper"


def test_cash_tag_fallback_and_beta_fixture_complete():
    b = normalize(load("beta"), "BETA")
    assert b.missing() == []
    assert b.tags["cash"][2025] == "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
    assert b.value("cash", 2025) == 36 * B
    assert b.period_end[2023] == date(2023, 9, 30)


def test_missing_metric_is_reported():
    facts = load("alpha")
    del facts["facts"]["us-gaap"]["PaymentsToAcquirePropertyPlantAndEquipment"]
    f = normalize(facts, "ALPHA")
    assert ("capex", 2025) in f.missing() and len(f.missing()) == 5
    assert f.warnings and "Capex 2021" in f.warnings[0]


def test_table_text():
    t = normalize(load("alpha"), "ALPHA").table_text()
    assert "Выручка" in t and "281,000" in t and "Совокупный долг" in t


# --- refusals -------------------------------------------------------------------------

@pytest.mark.parametrize("sic", [6021, 6311, 6798, 6000, 6799])
def test_financial_companies_refused(sic):
    with pytest.raises(FinancialCompanyError) as e:
        normalize(load("alpha"), "JPM", sic=sic)
    assert "финансовая компания" in e.value.message and str(sic) in e.value.message


def test_non_financial_sic_accepted():
    assert normalize(load("alpha"), "X", sic=7372).years


def test_non_us_gaap_refused():
    with pytest.raises(NotUSGAAPError) as e:
        normalize({"facts": {"dei": {}, "ifrs-full": {"Revenue": {}}}}, "TSM", sic=3674)
    assert "не в US GAAP" in e.value.message and "ifrs-full" in e.value.message


def test_no_annual_revenue_refused():
    facts = load("alpha")
    for tag in ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"):
        facts["facts"]["us-gaap"].pop(tag)
    with pytest.raises(NoAnnualDataError):
        normalize(facts, "ALPHA")


# --- beta ------------------------------------------------------------------------------

def test_ols_beta_hand_example():
    # market m = [1%, -2%, 3%], stock s = [2%, -3%, 5%]
    # mean m = 0.0066667, deviations 0.0033333, -0.0266667, 0.0233333
    # mean s = 0.0133333, deviations 0.0066667, -0.0433333, 0.0366667
    # cov sum = 2.2222e-5 + 1.155556e-3 + 8.555556e-4 = 2.0333333e-3
    # var sum = 1.1111e-5 + 7.111111e-4 + 5.444444e-4 = 1.2666667e-3
    # beta = 2.0333333e-3 / 1.2666667e-3 = 1.6052632; Blume = 0.67*1.6052632 + 0.33 = 1.4055263
    b = ols_beta([0.02, -0.03, 0.05], [0.01, -0.02, 0.03])
    assert b == pytest.approx(1.6052632, rel=1e-6)
    assert blume(b) == pytest.approx(1.4055263, rel=1e-6)
    assert blume(1.0) == pytest.approx(1.0)


def test_weekly_closes_take_last_day_of_week():
    daily = {date(2026, 11, 23): 1.0, date(2026, 11, 25): 2.0, date(2026, 11, 27): 3.0,
             date(2026, 11, 30): 4.0}
    assert weekly_closes(daily) == {date(2026, 11, 27): 3.0, date(2026, 11, 30): 4.0}


def test_estimate_beta_two_years_weekly():
    # 3 years of Friday closes; stock weekly return = 1.5 * market + 0.1% -> beta exactly 1.5
    rng = np.random.default_rng(3)
    start = date(2023, 12, 1)                      # a Friday
    fridays = [start + timedelta(weeks=i) for i in range(157)]
    m_price, s_price, market, stock = 100.0, 50.0, {}, {}
    for i, d in enumerate(fridays):
        if i:
            r = rng.normal(0.002, 0.02)
            m_price *= 1 + r
            s_price *= 1 + 1.5 * r + 0.001
        market[d], stock[d] = m_price, s_price
    est = estimate_beta(stock, market, today=fridays[-1])
    assert est.raw == pytest.approx(1.5, abs=1e-9)
    assert est.adjusted == pytest.approx(0.67 * 1.5 + 0.33)    # 1.335
    assert 103 <= est.n_weeks <= 105                            # ~2 years, not 3
    assert est.start >= fridays[-1] - timedelta(days=731)


def test_estimate_beta_needs_history():
    d = {date(2026, 1, 2) + timedelta(weeks=i): 100.0 + i for i in range(10)}
    with pytest.raises(ValueError):
        estimate_beta(d, d)


# --- SEC client: User-Agent, 24h disk cache, rate limit --------------------------------

def mock_sec(calls):
    tickers = {"0": {"cik_str": 1000001, "ticker": "ALPHA", "title": "ALPHA TEST CORP"},
               "1": {"cik_str": 1000003, "ticker": "BANK", "title": "BANK"}}
    alpha = load("alpha")

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        assert request.headers["User-Agent"] == "Test Student test@example.com"
        path = request.url.path
        if path.endswith("company_tickers.json"):
            return httpx.Response(200, json=tickers)
        if path.endswith("CIK0001000001.json") and "submissions" in path:
            return httpx.Response(200, json={"name": "ALPHA TEST CORP", "sic": "7372",
                                             "sicDescription": "Prepackaged Software"})
        if path.endswith("CIK0001000003.json") and "submissions" in path:
            return httpx.Response(200, json={"name": "BANK", "sic": "6021"})
        if path.endswith("CIK0001000001.json") and "companyfacts" in path:
            return httpx.Response(200, json=alpha)
        if path.endswith("CIK0001000003.json") and "companyfacts" in path:
            return httpx.Response(200, json=alpha)
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler),
                        headers={"User-Agent": "Test Student test@example.com"})


def test_company_facts_disk_cache_24h(tmp_path, monkeypatch):
    monkeypatch.setattr(edgar.time, "sleep", lambda s: None)
    calls = []
    sec = SecClient("Test Student test@example.com", cache_dir=tmp_path, http=mock_sec(calls))
    info = sec.company_info("alpha")
    assert (info.cik, info.sic, info.name) == (1000001, 7372, "ALPHA TEST CORP")
    facts = sec.company_facts(info.cik)
    assert facts["entityName"] == "ALPHA TEST CORP"
    n = len(calls)
    sec.company_facts(info.cik)                           # cached
    assert len(calls) == n
    f = tmp_path / "companyfacts" / "CIK0001000001.json"
    old = time.time() - 25 * 3600                         # older than 24 h -> refetch
    os.utime(f, (old, old))
    sec.company_facts(info.cik)
    assert len(calls) == n + 1


def test_rate_limit_at_most_8_per_second(tmp_path, monkeypatch):
    slept = []
    clock = {"t": 1000.0}
    monkeypatch.setattr(edgar.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(edgar.time, "sleep", lambda s: slept.append(s))
    sec = SecClient("Test Student test@example.com", cache_dir=tmp_path, http=mock_sec([]))
    sec._get_json("https://data.sec.gov/submissions/CIK0001000001.json")
    sec._get_json("https://data.sec.gov/submissions/CIK0001000001.json")   # same instant
    assert slept and slept[-1] == pytest.approx(1 / 8)


def test_no_user_agent_refused(tmp_path):
    with pytest.raises(SecUnavailable):
        SecClient("", cache_dir=tmp_path).company_info("ALPHA")


# --- service ---------------------------------------------------------------------------

def test_valuation_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(edgar.time, "sleep", lambda s: None)
    sec = SecClient("Test Student test@example.com", cache_dir=tmp_path, http=mock_sec([]))
    engine = init_db("sqlite://")
    sf = make_session_factory(engine)
    today = date(2026, 11, 27)
    days = [today - timedelta(days=i) for i in range(800, -1, -1) if (today - timedelta(days=i)).weekday() < 5]
    rng = np.random.default_rng(5)
    spy, alpha, ps, pa = {}, {}, 400.0, 300.0
    for d in days:
        r = rng.normal(0.0004, 0.01)
        ps *= 1 + r
        pa *= 1 + 1.2 * r + rng.normal(0, 0.005)
        spy[d], alpha[d] = D(str(round(ps, 4))), D(str(round(pa, 4)))
    broker = FakeBroker(bid="299", ask="301",
                        closes={"SPY": list(spy.items()), "ALPHA": list(alpha.items())})
    risk = RiskService(sf, lambda tg: broker, today=lambda: today)
    svc = ValuationDataService(sec, risk, lambda: (D("0.043"), "RF_FALLBACK"))
    inp = svc.inputs(1, "ALPHA")
    assert inp.fundamentals.years[-1] == 2025 and inp.rf == D("0.043")
    assert inp.price == D("300")
    assert 0.9 < inp.beta.raw < 1.5 and inp.beta.adjusted == pytest.approx(blume(inp.beta.raw))
    assert inp.beta.n_weeks >= 100
    with pytest.raises(FinancialCompanyError):
        svc.fundamentals("BANK")
    engine.dispose()


# --- stock splits and composite tags (found on live NVDA / MSFT data) ------------------

def test_split_adjustment():
    from app.services.fundamentals import adjust_for_splits
    # pre-split filing reports 2,535m; after a 10:1 split later years show ~25,000m
    shares = {2022: D("2535e6"), 2023: D("25070e6"), 2024: D("24940e6")}
    note = adjust_for_splits(shares)
    assert shares[2022] == D("25350e6") and shares[2023] == D("25070e6")
    assert note == "Число акций скорректировано на сплит 10:1 между 2022 и 2023."
    # ordinary buybacks (-2%/year) are not splits
    s2 = {2024: D("100"), 2025: D("98")}
    assert adjust_for_splits(s2) is None and s2[2024] == D("100")


def test_split_detected_in_normalize():
    facts = load("alpha")
    entries = facts["facts"]["us-gaap"]["WeightedAverageNumberOfDilutedSharesOutstanding"]["units"]["shares"]
    for e in entries:                       # pretend everything up to FY2022 was pre 4:1 split
        if e["end"] <= "2022-06-30":
            e["val"] = e["val"] // 4
    f = normalize(facts, "ALPHA")
    assert f.value("diluted_shares", 2021) == D("7608000000")     # 1,902,000,000 * 4
    assert any("сплит 4:1" in w for w in f.warnings)


def test_composite_d_and_a_fallback():
    facts = load("alpha")
    g = facts["facts"]["us-gaap"]
    dda = g.pop("DepreciationDepletionAndAmortization")
    g["Depreciation"] = copy.deepcopy(dda)
    amort = copy.deepcopy(dda)
    for e in amort["units"]["USD"]:
        e["val"] = 1 * 10 ** 9
    g["AmortizationOfIntangibleAssets"] = amort
    f = normalize(facts, "ALPHA")
    # 2025: depreciation 34 + amortization 1 = 35
    assert f.value("d_and_a", 2025) == 35 * B
    assert f.tags["d_and_a"][2025] == "Depreciation+AmortizationOfIntangibleAssets"
