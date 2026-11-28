"""Data layer for valuation (Phase 8): normalized 5-year fundamentals from SEC companyfacts,
risk-free rate, Blume-adjusted beta.

companyfacts rules:
- only us-gaap facts from annual reports: form 10-K (amendments 10-K/A accepted), fp == "FY";
- one value per fiscal year: the year is the calendar year of the period end; duration
  facts (income/cash flow) must cover ~a year (330-400 days), so the 10-K's quarterly
  breakdowns are ignored; instant facts (balance sheet) take the value at period end;
- a 10-K repeats prior years as comparatives: for each period the latest filed value wins
  (restatements);
- per metric a list of XBRL tags is tried in order, per year (companies switch tags).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import Callable, Mapping, Sequence

import numpy as np

log = logging.getLogger(__name__)

YEARS = 5
ANNUAL_FORMS = {"10-K", "10-K/A"}
MIN_DAYS, MAX_DAYS = 330, 400

# metric -> (kind, [tags in priority order], unit); a tuple of tags = their sum
TAGS: dict[str, tuple[str, list, str]] = {
    "revenue": ("duration", [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueGoodsNet",
    ], "USD"),
    "operating_income": ("duration", ["OperatingIncomeLoss"], "USD"),
    "d_and_a": ("duration", [
        "DepreciationDepletionAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "DepreciationAndAmortization",
        # composite (sum, first tag required): e.g. Microsoft tags its cash-flow D&A line
        # with a company-specific tag, so us-gaap only has the two parts
        ("Depreciation", "AmortizationOfIntangibleAssets"),
    ], "USD"),
    "capex": ("duration", [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsForCapitalImprovements",
    ], "USD"),
    "tax_expense": ("duration", ["IncomeTaxExpenseBenefit"], "USD"),
    "pretax_income": ("duration", [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic",
    ], "USD"),
    "current_assets": ("instant", ["AssetsCurrent"], "USD"),
    "total_assets": ("instant", ["Assets"], "USD"),        # optional: for historical ROIC
    "current_liabilities": ("instant", ["LiabilitiesCurrent"], "USD"),
    "cash": ("instant", [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "Cash",
    ], "USD"),
    # optional: cash-like securities, excluded from NWC and netted against debt
    "short_term_investments": ("instant", [
        "ShortTermInvestments",
        "MarketableSecuritiesCurrent",
        "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
        # conservative last resort (only debt securities maturing within a year)
        "AvailableForSaleSecuritiesDebtMaturitiesWithinOneYearFairValue",
    ], "USD"),
    "diluted_shares": ("duration", [
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
    ], "shares"),
}

# total_debt is composite: long-term part (first available) + short-term borrowings
DEBT_LONG = [["LongTermDebt"],                                  # incl. current maturities
             ["LongTermDebtNoncurrent", "LongTermDebtCurrent"],
             ["LongTermDebtAndCapitalLeaseObligations", "LongTermDebtAndCapitalLeaseObligationsCurrent"],
             ["DebtInstrumentCarryingAmount"]]
DEBT_SHORT = ["ShortTermBorrowings", "CommercialPaper"]

METRICS = list(TAGS) + ["total_debt"]
KEY_METRICS = ["revenue", "operating_income", "d_and_a", "capex", "tax_expense",
               "pretax_income", "current_assets", "current_liabilities", "cash",
               "total_debt", "diluted_shares"]
METRIC_TITLES = {
    "revenue": "Выручка", "operating_income": "Операционная прибыль (EBIT)",
    "d_and_a": "Амортизация (D&A)", "capex": "Capex", "tax_expense": "Налог на прибыль",
    "pretax_income": "Прибыль до налогов", "current_assets": "Оборотные активы",
    "current_liabilities": "Краткосрочные обязательства", "cash": "Денежные средства",
    "total_debt": "Совокупный долг", "diluted_shares": "Акции (разводнённые)",
    "short_term_investments": "Краткоср. инвестиции",
    "total_assets": "Активы (всего)",
}


class ValuationDataError(Exception):
    """Base class: the company can't be valued with this model; .message is user-facing (ru)."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class FinancialCompanyError(ValuationDataError):
    pass


class NotUSGAAPError(ValuationDataError):
    pass


class NoAnnualDataError(ValuationDataError):
    pass


def check_supported(sic: int | None, facts: Mapping, symbol: str) -> None:
    if sic is not None and 6000 <= sic <= 6799:
        raise FinancialCompanyError(
            f"{symbol} — финансовая компания (SIC {sic}). DCF по свободному денежному потоку "
            "(FCFF) к банкам, страховым и REIT не применяют: долг для них — сырьё бизнеса, "
            "а не источник финансирования. Нужны другие модели (P/B, дивидендная модель)."
        )
    if "us-gaap" not in (facts.get("facts") or {}):
        namespaces = ", ".join(sorted((facts.get("facts") or {}).keys())) or "нет данных"
        raise NotUSGAAPError(
            f"{symbol}: отчётность не в US GAAP (в XBRL есть только: {namespaces}). "
            "Модель рассчитана на теги us-gaap; иностранные эмитенты (20-F, IFRS) не поддерживаются."
        )


@dataclass
class Fundamentals:
    symbol: str
    cik: int | None
    name: str
    years: list[int]                                   # oldest -> newest
    rows: dict[str, dict[int, Decimal | None]]
    tags: dict[str, dict[int, str]] = field(default_factory=dict)
    period_end: dict[int, date] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def value(self, metric: str, year: int | None = None) -> Decimal | None:
        year = self.years[-1] if year is None else year
        return self.rows.get(metric, {}).get(year)

    def missing(self, metrics: Sequence[str] = KEY_METRICS) -> list[tuple[str, int]]:
        return [(m, y) for m in metrics for y in self.years if self.rows.get(m, {}).get(y) is None]

    def table_text(self, scale: Decimal = Decimal("1e6")) -> str:
        head = "Показатель, $ млн".ljust(30) + "".join(f"{y:>12}" for y in self.years)
        lines = [f"{self.name} ({self.symbol}), 10-K", head]
        for m in METRICS:
            cells = []
            for y in self.years:
                v = self.rows[m].get(y)
                if v is None:
                    cells.append(f"{'—':>12}")
                elif m == "diluted_shares":
                    cells.append(f"{float(v) / 1e6:>12,.0f}")
                else:
                    cells.append(f"{float(v / scale):>12,.0f}")
            title = METRIC_TITLES[m] + (", млн шт." if m == "diluted_shares" else "")
            lines.append(title.ljust(30)[:30] + "".join(cells))
        return "\n".join(lines)


def _parse_date(s: str | None) -> date | None:
    return date.fromisoformat(s) if s else None


def annual_values(facts: Mapping, tag: str, kind: str, unit: str) -> dict[date, tuple[Decimal, str]]:
    """{period_end: (value, filed)} for annual 10-K facts of one tag."""
    entries = ((((facts.get("facts") or {}).get("us-gaap") or {}).get(tag) or {})
               .get("units") or {}).get(unit) or []
    best: dict[date, tuple[Decimal, str]] = {}
    for e in entries:
        if e.get("form") not in ANNUAL_FORMS or e.get("fp") != "FY":
            continue
        end = _parse_date(e.get("end"))
        if end is None or e.get("val") is None:
            continue
        if kind == "duration":
            start = _parse_date(e.get("start"))
            if start is None or not (MIN_DAYS <= (end - start).days <= MAX_DAYS):
                continue
        filed = e.get("filed") or ""
        if end not in best or filed > best[end][1]:
            best[end] = (Decimal(str(e["val"])), filed)
    return best


def _by_year(values: Mapping[date, tuple[Decimal, str]]) -> dict[int, tuple[Decimal, date]]:
    out: dict[int, tuple[Decimal, date]] = {}
    for end, (v, _) in values.items():
        y = end.year
        if y not in out or end > out[y][1]:
            out[y] = (v, end)
    return out


def _tag_by_year(facts: Mapping, tag, kind: str, unit: str) -> dict[int, tuple[Decimal, date, str]]:
    """Single tag or composite (tuple: sum of parts, the first part is required)."""
    if isinstance(tag, str):
        return {y: (v, end, tag) for y, (v, end) in
                _by_year(annual_values(facts, tag, kind, unit)).items()}
    parts = [_by_year(annual_values(facts, t, kind, unit)) for t in tag]
    out = {}
    for y, (v0, end) in parts[0].items():
        total, used = v0, [tag[0]]
        for t, series in zip(tag[1:], parts[1:]):
            if y in series:
                total += series[y][0]
                used.append(t)
        out[y] = (total, end, "+".join(used))
    return out


COMMON_SPLITS = (2, 3, 4, 5, 7, 8, 10, 15, 20, 25, 40, 50)


def adjust_for_splits(shares: dict[int, Decimal | None]) -> str | None:
    """Restate older share counts after a stock split, in place.

    A 10-K filed before a split reports the old share count; later 10-Ks restate only the
    years they still show. A jump of ~k times (k a usual split ratio) between consecutive
    years is treated as a split and older years are multiplied by k.
    """
    years = sorted(y for y, v in shares.items() if v)
    notes = []
    for newer, older in zip(reversed(years), list(reversed(years))[1:]):
        ratio = float(shares[newer] / shares[older])
        for k in COMMON_SPLITS:
            if abs(ratio - k) / k < 0.15:
                for y in years:
                    if y <= older:
                        shares[y] = shares[y] * k
                notes.append(f"{k}:1 между {older} и {newer}")
                break
    if notes:
        return "Число акций скорректировано на сплит " + ", ".join(notes) + "."
    return None


def normalize(facts: Mapping, symbol: str, sic: int | None = None, years: int = YEARS,
              name: str | None = None) -> Fundamentals:
    """companyfacts JSON -> Fundamentals for the last `years` fiscal years."""
    check_supported(sic, facts, symbol)
    per_metric: dict[str, dict[int, tuple[Decimal, str]]] = {}
    year_end: dict[int, date] = {}
    for metric, (kind, tags, unit) in TAGS.items():
        got: dict[int, tuple[Decimal, str]] = {}
        for tag in tags:
            for y, (v, end, label) in _tag_by_year(facts, tag, kind, unit).items():
                if y not in got:                       # earlier tag in the list wins
                    got[y] = (v, label)
                    if metric == "revenue":
                        year_end[y] = max(year_end.get(y, end), end)
        per_metric[metric] = got

    revenue_years = sorted(per_metric["revenue"])
    if not revenue_years:
        raise NoAnnualDataError(f"{symbol}: в companyfacts нет годовой выручки из 10-K.")
    sel = revenue_years[-years:]

    # composite total debt
    def tag_year(tag: str) -> dict[int, Decimal]:
        return {y: v for y, (v, _) in _by_year(annual_values(facts, tag, "instant", "USD")).items()}

    debt: dict[int, tuple[Decimal, str]] = {}
    short = [tag_year(t) for t in DEBT_SHORT]
    long_groups = [[tag_year(t) for t in group] for group in DEBT_LONG]
    for y in sel:
        for group, series in zip(DEBT_LONG, long_groups):
            if all(y in s for s in series) or (len(series) > 1 and y in series[0]):
                lt = sum((s.get(y, Decimal(0)) for s in series), Decimal(0))
                st = sum((s.get(y, Decimal(0)) for s in short), Decimal(0))
                used = [t for t, s in zip(group, series) if y in s] + \
                       [t for t, s in zip(DEBT_SHORT, short) if y in s]
                debt[y] = (lt + st, "+".join(used))
                break
        else:
            if any(y in s for s in short):
                debt[y] = (sum((s.get(y, Decimal(0)) for s in short), Decimal(0)),
                           "+".join(t for t, s in zip(DEBT_SHORT, short) if y in s))
    per_metric["total_debt"] = debt

    rows = {m: {y: per_metric[m].get(y, (None, None))[0] for y in sel} for m in METRICS}
    split_note = adjust_for_splits(rows["diluted_shares"])
    tags = {m: {y: per_metric[m][y][1] for y in sel if y in per_metric[m]} for m in METRICS}
    f = Fundamentals(symbol=symbol.upper(), cik=facts.get("cik"),
                     name=name or facts.get("entityName") or symbol.upper(),
                     years=sel, rows=rows, tags=tags,
                     period_end={y: year_end[y] for y in sel if y in year_end})
    if split_note:
        f.warnings.append(split_note)
    if len(sel) < years:
        f.warnings.append(f"Доступно только {len(sel)} лет годовой отчётности из {years}.")
    missing = f.missing()
    if missing:
        f.warnings.append("Нет данных: " + ", ".join(f"{METRIC_TITLES[m]} {y}" for m, y in missing))
    return f


# ---------------------------------------------------------------------------
# Beta
# ---------------------------------------------------------------------------

BETA_YEARS = 2
BLUME_WEIGHT = 0.67


def weekly_closes(daily: Mapping[date, float]) -> dict[date, float]:
    """Last close of each ISO week, keyed by that (last trading) day."""
    out: dict[tuple[int, int], tuple[date, float]] = {}
    for d in sorted(daily):
        out[d.isocalendar()[:2]] = (d, daily[d])
    return {d: v for d, v in sorted(out.values())}


def returns_from(prices: Mapping[date, float]) -> dict[date, float]:
    ds = sorted(prices)
    return {ds[i]: prices[ds[i]] / prices[ds[i - 1]] - 1 for i in range(1, len(ds))}


def ols_beta(stock: Sequence[float], market: Sequence[float]) -> float:
    s, m = np.asarray(stock, dtype=float), np.asarray(market, dtype=float)
    if len(s) != len(m) or len(s) < 3:
        raise ValueError("need >= 3 paired returns")
    dm = m - m.mean()
    var = float(dm @ dm)
    if var == 0:
        raise ValueError("market returns have zero variance")
    return float((s - s.mean()) @ dm / var)


def blume(beta: float) -> float:
    return BLUME_WEIGHT * beta + (1 - BLUME_WEIGHT)


@dataclass(frozen=True)
class BetaEstimate:
    raw: float
    adjusted: float
    n_weeks: int
    start: date
    end: date


def estimate_beta(stock_daily: Mapping[date, float], market_daily: Mapping[date, float],
                  years: int = BETA_YEARS, today: date | None = None) -> BetaEstimate:
    """OLS beta on weekly returns over the last `years` years, with Blume adjustment."""
    today = today or max(list(stock_daily) + list(market_daily), default=date.today())
    cutoff = today - timedelta(days=int(365.25 * years))
    rs = returns_from(weekly_closes({d: p for d, p in stock_daily.items() if d >= cutoff}))
    rm = returns_from(weekly_closes({d: p for d, p in market_daily.items() if d >= cutoff}))
    common = sorted(set(rs) & set(rm))
    if len(common) < 26:
        raise ValueError(f"мало недельных доходностей для беты: {len(common)} (нужно ≥ 26)")
    b = ols_beta([rs[d] for d in common], [rm[d] for d in common])
    return BetaEstimate(raw=b, adjusted=blume(b), n_weeks=len(common),
                        start=common[0], end=common[-1])


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

@dataclass
class ValuationInputs:
    fundamentals: Fundamentals
    rf: Decimal
    rf_source: str
    beta: BetaEstimate | None
    price: Decimal | None
    notes: list[str] = field(default_factory=list)


class ValuationDataService:
    """Blocking: call via asyncio.to_thread."""

    def __init__(self, sec, risk_service, rf_provider: Callable[[], tuple[Decimal, str]],
                 benchmark: str = "SPY") -> None:
        self.sec = sec
        self.risk = risk_service          # price cache (Alpaca daily bars)
        self.rf_provider = rf_provider
        self.benchmark = benchmark

    def fundamentals(self, symbol: str) -> Fundamentals:
        symbol = symbol.upper()
        info = self.sec.company_info(symbol)
        if info is None:
            raise ValuationDataError(f"{symbol}: тикер не найден в SEC EDGAR.")
        facts = self.sec.company_facts(info.cik)
        if not facts:
            raise ValuationDataError(f"{symbol}: у SEC нет XBRL-данных (companyfacts).")
        return normalize(facts, symbol, sic=info.sic, name=info.name)

    def beta(self, tg_id: int, symbol: str) -> BetaEstimate | None:
        broker = self.risk._broker(tg_id)
        closes = self.risk.closes([symbol, self.benchmark], broker,
                                  calendar_days=int(365.25 * BETA_YEARS) + 14)
        try:
            return estimate_beta(closes.get(symbol) or {}, closes.get(self.benchmark) or {})
        except ValueError as exc:
            log.info("beta for %s unavailable: %s", symbol, exc)
            return None

    def inputs(self, tg_id: int, symbol: str) -> ValuationInputs:
        f = self.fundamentals(symbol)
        rf, source = self.rf_provider()
        beta = self.beta(tg_id, symbol)
        notes = list(f.warnings)
        if beta is None:
            notes.append("Бета не посчитана (нет 2 лет цен из Alpaca) — будет использовано 1.0.")
        price = None
        broker = self.risk._broker(tg_id)
        if broker is not None:
            try:
                q = broker.latest_quote(symbol)
                price = (q.bid + q.ask) / 2 if q.bid and q.ask else (q.ask or q.bid)
            except Exception as exc:
                log.info("quote for %s unavailable: %r", symbol, exc)
        return ValuationInputs(f, rf, source, beta, price, notes)
