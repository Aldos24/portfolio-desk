"""DCF valuation engine (FCFF, 5-year forecast, value-driver terminal value).

Default assumptions from the last years of 10-K data (Phase 8):
- revenue growth starts at the 3-year CAGR and converges linearly to g over 5 years:
  g_i = g0 + (g - g0) * i / 5, i = 1..5 (year 5 equals g);
- EBIT margin = mean of the last 3 years; tax rate = effective rate of the last 3 years
  (sum tax / sum pretax), clipped to 10-30%;
- D&A, capex and net working capital as % of revenue (3-year means);
  NWC = (current assets - cash - short-term investments) - current liabilities,
  ΔNWC_i = nwc% * (R_i - R_{i-1});
- WACC = E/V * (rf + beta * ERP) + D/V * Rd * (1 - t), market-value weights
  (E = price * diluted shares, D = total debt), Rd = rf + DEBT_SPREAD; g = 2.5%;
- RONIC (return on new invested capital) = historical ROIC, clipped to [WACC, 25%];
  ROIC_y = EBIT_y (1 - t) / (total assets - cash - short-term investments - current liabilities).

Reinvestment is tied to growth (otherwise a capex boom would be extrapolated forever):
  reinvestment rate RR = (capex - D&A + ΔNWC) / NOPAT;
  year 1 uses the historical percentages; RR then converges linearly to the
  steady state g / RONIC in year 5 (capex is what makes the identity hold).
FCFF_i = NOPAT_i + D&A_i - capex_i - ΔNWC_i = NOPAT_i (1 - RR_i), discounted at year end.
TV = NOPAT_5 (1 + g) (1 - g / RONIC) / (WACC - g)        (value-driver formula)
Equity = EV - (debt - cash - short-term investments); price = equity / shares.
All money math is Decimal; only CAGR's fractional root goes through float.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal, ROUND_HALF_UP
from typing import Mapping

D = Decimal
ZERO = D("0")
YEARS = 5
DEFAULT_G = D("0.025")
DEFAULT_ERP = D("0.045")
DEBT_SPREAD = D("0.015")
TAX_MIN, TAX_MAX = D("0.10"), D("0.30")
RONIC_MAX = D("0.25")
WACC_STEPS = (D("-0.01"), D("-0.005"), ZERO, D("0.005"), D("0.01"))
G_STEPS = (D("-0.005"), D("-0.0025"), ZERO, D("0.0025"), D("0.005"))

OVERRIDABLE = ("wacc", "terminal_growth", "revenue_growth", "ebit_margin", "tax_rate",
               "erp", "beta", "ronic")
KEY_TITLES = {"wacc": "WACC", "terminal_growth": "g (терм. рост)",
              "revenue_growth": "стартовый рост выручки", "ebit_margin": "EBIT-маржа",
              "tax_rate": "налог", "erp": "ERP", "beta": "бета",
              "ronic": "RONIC (доходность новых инвестиций)"}


class ValuationError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def q(x: Decimal, places: str = "0.000001") -> Decimal:
    return x.quantize(D(places), rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Assumptions:
    revenue_growth: Decimal        # start growth (g0); year i: g0 + (g - g0) * i/5
    terminal_growth: Decimal
    ebit_margin: Decimal
    tax_rate: Decimal
    da_pct: Decimal
    capex_pct: Decimal             # historical, used for year-1 reinvestment only
    nwc_pct: Decimal
    rf: Decimal
    erp: Decimal
    beta: Decimal
    cost_of_debt: Decimal          # pre-tax
    equity_weight: Decimal
    wacc_override: Decimal | None = None
    ronic: Decimal | None = None   # None -> RONIC = WACC (growth creates no value)

    @property
    def cost_of_equity(self) -> Decimal:
        return self.rf + self.beta * self.erp

    @property
    def wacc(self) -> Decimal:
        if self.wacc_override is not None:
            return self.wacc_override
        dw = 1 - self.equity_weight
        return self.equity_weight * self.cost_of_equity + dw * self.cost_of_debt * (1 - self.tax_rate)

    @property
    def effective_ronic(self) -> Decimal:
        return self.ronic if self.ronic is not None else self.wacc

    def growth_path(self) -> list[Decimal]:
        g0, g = self.revenue_growth, self.terminal_growth
        return [g0 + (g - g0) * i / YEARS for i in range(1, YEARS + 1)]

    def to_json(self) -> dict:
        return {k: (None if v is None else str(v)) for k, v in asdict(self).items()}

    @classmethod
    def from_json(cls, d: Mapping) -> "Assumptions":
        return cls(**{k: (None if v is None else D(v)) for k, v in d.items()})


@dataclass(frozen=True)
class BaseYear:
    year: int
    revenue: Decimal
    ebit: Decimal
    da: Decimal
    cash: Decimal                  # cash + short-term investments
    debt: Decimal
    shares: Decimal
    nwc: Decimal


@dataclass
class ForecastYear:
    year: int
    growth: Decimal
    revenue: Decimal
    ebit: Decimal
    nopat: Decimal
    da: Decimal
    capex: Decimal
    d_nwc: Decimal
    reinvestment: Decimal          # RR = (capex - D&A + ΔNWC) / NOPAT
    fcff: Decimal
    discount: Decimal
    pv: Decimal


@dataclass
class DCFResult:
    assumptions: Assumptions
    base: BaseYear
    forecast: list[ForecastYear]
    wacc: Decimal
    ronic: Decimal
    tv: Decimal
    pv_tv: Decimal
    ev: Decimal
    net_debt: Decimal
    equity: Decimal
    price: Decimal
    tv_share: Decimal
    ev_ebitda: Decimal | None
    warnings: list[str] = field(default_factory=list)

    @property
    def meaningful(self) -> bool:
        """A price can be shown only if the operating value and the equity are positive."""
        return self.ev > 0 and self.tv > 0 and self.equity > 0

    def problems(self) -> list[str]:
        out = []
        if self.forecast[-1].nopat <= 0:
            out.append("операционная прибыль после налогов в прогнозе отрицательная")
        if self.tv <= 0:
            out.append("терминальная стоимость отрицательная")
        if self.equity <= 0:
            out.append(f"долг ({bn(self.net_debt)} чистыми) превышает стоимость бизнеса "
                       f"({bn(self.ev)})")
        return out

    def to_json(self) -> dict:
        return {"price": str(self.price), "meaningful": self.meaningful, "ev": str(self.ev),
                "equity": str(self.equity), "wacc": str(self.wacc), "ronic": str(self.ronic),
                "tv_share": str(self.tv_share),
                "ev_ebitda": None if self.ev_ebitda is None else str(self.ev_ebitda),
                "base_year": self.base.year, "warnings": self.warnings,
                "fcff": [str(f.fcff) for f in self.forecast]}


# ---------------------------------------------------------------------------
# Defaults from history
# ---------------------------------------------------------------------------

def _mean(xs) -> Decimal:
    xs = list(xs)
    return sum(xs, ZERO) / len(xs)


def default_assumptions(f, rf: Decimal, beta: Decimal | None, price: Decimal | None,
                        erp: Decimal = DEFAULT_ERP, g: Decimal = DEFAULT_G
                        ) -> tuple[Assumptions, BaseYear, list[str]]:
    """f: services.fundamentals.Fundamentals (oldest -> newest years)."""
    notes: list[str] = []
    yrs = f.years
    if len(yrs) < 4:
        raise ValuationError(f"{f.symbol}: нужно минимум 4 года отчётности для CAGR за 3 года.")
    last3 = yrs[-3:]
    r = f.rows

    def need(metric: str, year: int) -> Decimal:
        v = r[metric].get(year)
        if v is None:
            raise ValuationError(f"{f.symbol}: нет показателя «{metric}» за {year}.")
        return v

    rev_now, rev_3 = need("revenue", yrs[-1]), need("revenue", yrs[-4])
    if rev_3 <= 0 or rev_now <= 0:
        raise ValuationError(f"{f.symbol}: выручка неположительная — DCF не построить.")
    cagr = D(str(round((float(rev_now) / float(rev_3)) ** (1 / 3) - 1, 6)))

    margin = q(_mean(need("operating_income", y) / need("revenue", y) for y in last3))
    tax_sum = sum((need("tax_expense", y) for y in last3), ZERO)
    pre_sum = sum((need("pretax_income", y) for y in last3), ZERO)
    raw_tax = tax_sum / pre_sum if pre_sum > 0 else TAX_MAX
    tax = q(min(max(raw_tax, TAX_MIN), TAX_MAX))
    if tax != q(raw_tax):
        notes.append(f"Эффективная ставка налога {float(raw_tax) * 100:.1f}% ограничена "
                     f"до {float(tax) * 100:.0f}% (коридор 10–30%).")
    da_pct = q(_mean(need("d_and_a", y) / need("revenue", y) for y in last3))
    capex_pct = q(_mean(need("capex", y) / need("revenue", y) for y in last3))

    def sti(y: int) -> Decimal:
        return r.get("short_term_investments", {}).get(y) or ZERO

    def nwc(y: int) -> Decimal:
        return (need("current_assets", y) - need("cash", y) - sti(y)) - need("current_liabilities", y)

    nwc_pct = q(_mean(nwc(y) / need("revenue", y) for y in last3))

    sti_rows = r.get("short_term_investments", {})
    if sti_rows.get(yrs[-1]) is None and any(sti_rows.get(y) for y in yrs[:-1]):
        notes.append(f"Краткосрочные инвестиции за {yrs[-1]} не найдены в XBRL (в прошлые годы "
                     "были) — чистый долг может быть завышен.")
    shares = need("diluted_shares", yrs[-1])
    debt = r["total_debt"].get(yrs[-1]) or ZERO
    if beta is None:
        beta = D("1")
        notes.append("Бета неизвестна — взята 1.0.")
    if price is not None and price > 0:
        e_val = price * shares
        ew = q(e_val / (e_val + debt)) if e_val + debt > 0 else D("1")
    else:
        ew = D("1")
        notes.append("Нет текущей цены — веса WACC: 100% капитал.")

    a = Assumptions(revenue_growth=cagr, terminal_growth=g, ebit_margin=margin, tax_rate=tax,
                    da_pct=da_pct, capex_pct=capex_pct, nwc_pct=nwc_pct, rf=rf, erp=erp,
                    beta=q(beta, "0.0001"), cost_of_debt=rf + DEBT_SPREAD, equity_weight=ew)

    # RONIC = historical ROIC on operating invested capital, clipped to [WACC, 25%]
    roics = []
    for y in last3:
        assets = r.get("total_assets", {}).get(y)
        if assets is None:
            continue
        ic = assets - need("cash", y) - sti(y) - need("current_liabilities", y)
        if ic > 0:
            roics.append(need("operating_income", y) * (1 - tax) / ic)
    if roics:
        roic = _mean(roics)
        ronic = q(min(max(roic, a.wacc), RONIC_MAX))
        if ronic != q(roic):
            notes.append(f"Исторический ROIC {float(roic) * 100:.1f}% ограничен до RONIC "
                         f"{float(ronic) * 100:.1f}% (коридор WACC–25%).")
        a = replace(a, ronic=ronic)
    else:
        notes.append("ROIC неизвестен (нет активов в XBRL) — RONIC = WACC: рост не создаёт "
                     "дополнительной стоимости.")

    base = BaseYear(year=yrs[-1], revenue=rev_now, ebit=need("operating_income", yrs[-1]),
                    da=need("d_and_a", yrs[-1]), cash=need("cash", yrs[-1]) + sti(yrs[-1]),
                    debt=debt, shares=shares, nwc=nwc(yrs[-1]))
    return a, base, notes


def apply_overrides(a: Assumptions, overrides: Mapping[str, Decimal]) -> Assumptions:
    kw = {}
    for k, v in overrides.items():
        if k == "wacc":
            kw["wacc_override"] = D(v)
        elif k in OVERRIDABLE:
            kw[k] = D(v)
    return replace(a, **kw)


# ---------------------------------------------------------------------------
# DCF
# ---------------------------------------------------------------------------

def run_dcf(a: Assumptions, base: BaseYear) -> DCFResult:
    wacc, g, ronic = a.wacc, a.terminal_growth, a.effective_ronic
    if wacc <= g:
        raise ValuationError(f"WACC ({float(wacc) * 100:.2f}%) не больше g "
                             f"({float(g) * 100:.2f}%): формула Гордона не работает.")
    if ronic <= g:
        raise ValuationError(f"RONIC ({float(ronic) * 100:.2f}%) не больше g "
                             f"({float(g) * 100:.2f}%): рост требует реинвестировать всю прибыль.")
    if base.shares <= 0:
        raise ValuationError("Число акций неположительное.")
    rr_t = g / ronic
    rows, prev_rev, rr_1 = [], base.revenue, None
    for i, gi in enumerate(a.growth_path(), start=1):
        rev = prev_rev * (1 + gi)
        ebit = rev * a.ebit_margin
        nopat = ebit * (1 - a.tax_rate)
        da = rev * a.da_pct
        d_nwc = a.nwc_pct * (rev - prev_rev)
        if i == 1 and nopat > 0:
            rr_1 = (rev * a.capex_pct - da + d_nwc) / nopat
        rr = rr_t if rr_1 is None else rr_1 + (rr_t - rr_1) * (i - 1) / (YEARS - 1)
        capex = da + rr * nopat - d_nwc
        fcff = nopat + da - capex - d_nwc          # = nopat * (1 - rr)
        disc = (1 + wacc) ** i
        rows.append(ForecastYear(base.year + i, gi, rev, ebit, nopat, da, capex, d_nwc, rr,
                                 fcff, disc, fcff / disc))
        prev_rev = rev
    tv = rows[-1].nopat * (1 + g) * (1 - rr_t) / (wacc - g)
    pv_tv = tv / rows[-1].discount
    ev = sum((r.pv for r in rows), ZERO) + pv_tv
    net_debt = base.debt - base.cash
    equity = ev - net_debt
    price = equity / base.shares
    ebitda = base.ebit + base.da
    res = DCFResult(a, base, rows, wacc, ronic, tv, pv_tv, ev, net_debt, equity, price,
                    tv_share=pv_tv / ev if ev > 0 else ZERO,
                    ev_ebitda=ev / ebitda if ebitda > 0 else None)
    res.warnings = sanity_checks(res)
    return res


def sanity_checks(r: DCFResult) -> list[str]:
    a, w = r.assumptions, []
    if a.terminal_growth >= a.rf:
        w.append(f"g {pct(a.terminal_growth)} ≥ безрисковой ставки {pct(a.rf)}: компания "
                 "«вечно» растёт быстрее экономики — завышает стоимость.")
    if r.wacc - a.terminal_growth < D("0.02"):
        w.append(f"WACC − g = {pct(r.wacc - a.terminal_growth)} < 2 п.п.: терминальная "
                 "стоимость крайне чувствительна к допущениям.")
    if r.tv_share > D("0.75"):
        w.append(f"Терминальная стоимость — {pct(r.tv_share, 0)} EV (> 75%): оценка держится "
                 "на допущениях о далёком будущем.")
    if r.ev_ebitda is None:
        w.append("EBITDA ≤ 0: мультипликатор EV/EBITDA не определён.")
    elif not (D("3") <= r.ev_ebitda <= D("40")):
        w.append(f"Implied EV/EBITDA {float(r.ev_ebitda):.1f}x вне разумного диапазона 3–40x.")
    if r.forecast[0].reinvestment > 1:
        w.append(f"По истории компания реинвестирует {pct(r.forecast[0].reinvestment, 0)} "
                 "прибыли (инвестиционный бум): свободный поток в первые годы отрицательный, "
                 "модель предполагает, что доля реинвестиций снизится до устойчивой.")
    return w


def sensitivity(a: Assumptions, base: BaseYear) -> list[list[Decimal | None]]:
    """Price per share: rows WACC −1…+1 п.п., columns g −0.5…+0.5 п.п."""
    table = []
    for dw in WACC_STEPS:
        row = []
        for dg in G_STEPS:
            aa = replace(a, wacc_override=a.wacc + dw, terminal_growth=a.terminal_growth + dg)
            try:
                res = run_dcf(aa, base)
                row.append(res.price if res.meaningful else None)
            except ValuationError:
                row.append(None)
        table.append(row)
    return table


def implied_growth(a: Assumptions, base: BaseYear, market_price: Decimal | None,
                   lo: Decimal = D("-0.30"), hi: Decimal = D("3.00")) -> Decimal | None:
    """Reverse DCF: start revenue growth g0 at which the model price equals the market price.

    Everything else is kept; None if the market price is out of reach in [lo, hi].
    """
    if not market_price or market_price <= 0:
        return None

    def price_at(g0: Decimal) -> Decimal | None:
        try:
            return run_dcf(replace(a, revenue_growth=g0), base).price
        except ValuationError:
            return None

    p_lo, p_hi = price_at(lo), price_at(hi)
    if p_lo is None or p_hi is None or not (p_lo <= market_price <= p_hi):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        p = price_at(mid)
        if p is None:
            return None
        if p < market_price:
            lo = mid
        else:
            hi = mid
    return q((lo + hi) / 2, "0.0001")


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def pct(x: Decimal, digits: int = 2) -> str:
    return f"{float(x) * 100:.{digits}f}%"


def money(x: Decimal) -> str:
    v = float(x)
    return ("−" if v < 0 else "") + f"${abs(v):,.2f}"


def bn(x: Decimal) -> str:
    v = float(x) / 1e9
    return ("−" if v < 0 else "") + f"${abs(v):,.1f} млрд"


def sensitivity_text(a: Assumptions, table) -> str:
    head = "WACC\\g".ljust(8) + "".join(f"{float(a.terminal_growth + dg) * 100:>8.2f}%"
                                         for dg in G_STEPS)
    lines = [head]
    for dw, row in zip(WACC_STEPS, table):
        mark = "*" if dw == 0 else " "
        cells = "".join(f"{'—':>9}" if v is None else f"{float(v):>9,.0f}" for v in row)
        lines.append(f"{mark}{float(a.wacc + dw) * 100:5.2f}% " + cells)
    return "\n".join(lines)


def explanation(symbol: str, r: DCFResult, current: Decimal | None) -> str:
    """Template text: every number here comes from the model (the LLM may only rephrase it)."""
    a = r.assumptions
    path = r.forecast
    parts = [
        f"Выручка {symbol} в {r.base.year} году — {bn(r.base.revenue)}, за 3 года она росла "
        f"в среднем на {pct(a.revenue_growth, 1)} в год. Модель закладывает рост "
        f"{pct(path[0].growth, 1)} в первый год прогноза с плавным замедлением до "
        f"{pct(a.terminal_growth, 1)} к {path[-1].year} году.",
        f"При EBIT-марже {pct(a.ebit_margin, 1)} и налоге {pct(a.tax_rate, 1)} компания "
        f"реинвестирует {pct(path[0].reinvestment, 0)} прибыли в первый год и "
        f"{pct(path[-1].reinvestment, 0)} в устойчивом режиме (g / RONIC {pct(r.ronic, 1)}); "
        f"свободный денежный поток меняется с {bn(path[0].fcff)} до {bn(path[-1].fcff)}.",
        f"Денежные потоки дисконтируются по WACC {pct(r.wacc)}; терминальная стоимость даёт "
        f"{pct(r.tv_share, 0)} итоговой EV {bn(r.ev)}.",
    ]
    if r.meaningful:
        parts.append(f"За вычетом чистого долга {bn(r.net_debt)} на акцию приходится "
                     f"{money(r.price)}.")
        if current:
            up = r.price / current - 1
            parts.append(f"Это {'выше' if up >= 0 else 'ниже'} текущей цены {money(current)} на "
                         f"{pct(abs(up), 1)}.")
    return " ".join(parts)


def html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def valuation_text(symbol: str, version: int, r: DCFResult, current: Decimal | None,
                   table, overrides: Mapping[str, Decimal], notes: list[str],
                   explain: str, implied: Decimal | None = None) -> str:
    """HTML message for Telegram (parse_mode=HTML)."""
    a = r.assumptions
    lines = [f"📊 <b>DCF {symbol}</b> (версия {version}, база {r.base.year})"]
    if r.meaningful:
        lines.append(f"Целевая цена: <b>{money(r.price)}</b>")
        if current:
            up = r.price / current - 1
            lines.append(f"Текущая цена: {money(current)} · апсайд <b>{float(up) * 100:+.1f}%</b>")
    else:
        lines.append("⛔ <b>Модель не даёт осмысленной цены</b>: "
                     + html_escape("; ".join(r.problems())) + ".")
        if current:
            lines.append(f"Текущая цена: {money(current)}")
    if implied is not None:
        lines.append(f"Обратный DCF: текущая цена соответствует стартовому росту выручки "
                     f"<b>{pct(implied, 1)}</b> (по истории {pct(a.revenue_growth, 1)}) при тех же "
                     f"остальных допущениях")
    ov = set(overrides)

    def mark(k):
        return " ✏️" if k in ov else ""

    rr1, rr5 = r.forecast[0].reinvestment, r.forecast[-1].reinvestment
    lines += [
        "",
        "<b>Допущения</b>" + (" (✏️ — заданы вручную)" if ov else ""),
        f"• рост выручки: CAGR 3 года {pct(a.revenue_growth, 1)}{mark('revenue_growth')} → "
        f"год 1 {pct(r.forecast[0].growth, 1)} … год 5 {pct(a.terminal_growth, 1)}"
        f"{mark('terminal_growth')} (линейно)",
        f"• EBIT-маржа {pct(a.ebit_margin, 1)}{mark('ebit_margin')} · налог "
        f"{pct(a.tax_rate, 1)}{mark('tax_rate')}",
        f"• реинвестирование: год 1 {pct(rr1, 0)} прибыли (история: capex {pct(a.capex_pct, 1)}, "
        f"D&amp;A {pct(a.da_pct, 1)}, NWC {pct(a.nwc_pct, 1)} выручки) → год 5 {pct(rr5, 0)} "
        f"= g / RONIC {pct(r.ronic, 1)}{mark('ronic')}",
        f"• чистый долг {bn(r.net_debt)} (долг {bn(r.base.debt)} − кэш и краткоср. инвестиции "
        f"{bn(r.base.cash)})",
        f"• WACC {pct(r.wacc)}{mark('wacc')}"
        + ("" if a.wacc_override is not None else
           f" = {pct(a.equity_weight, 0)}×(rf {pct(a.rf)} + β {float(a.beta):.2f}{mark('beta')}"
           f" × ERP {pct(a.erp)}{mark('erp')}) + долг {pct(1 - a.equity_weight, 0)}×"
           f"{pct(a.cost_of_debt)}×(1−t)"),
        f"• EV {bn(r.ev)} · TV {pct(r.tv_share, 0)} EV · EV/EBITDA "
        + ("—" if r.ev_ebitda is None else f"{float(r.ev_ebitda):.1f}x"),
    ]
    warn = list(notes) + r.warnings
    if warn:
        lines.append("")
        lines.append("<b>Предупреждения</b>")
        lines += ["⚠️ " + html_escape(w) for w in warn]
    lines += ["", "<b>Чувствительность цены</b> (WACC × g):",
              "<pre>" + html_escape(sensitivity_text(a, table)) + "</pre>",
              html_escape(explain),
              "",
              f"Изменить допущение: «{symbol} wacc 9%», «{symbol} g 2%», «{symbol} маржа 40%», "
              f"«{symbol} ronic 15%»."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Service: versions in the valuations table
# ---------------------------------------------------------------------------

@dataclass
class ValuationOutcome:
    symbol: str
    version: int
    result: DCFResult
    table: list
    current: Decimal | None
    overrides: dict[str, Decimal]
    notes: list[str]
    implied_growth: Decimal | None = None

    @property
    def upside(self) -> Decimal | None:
        if not self.current or not self.result.meaningful:
            return None
        return self.result.price / self.current - 1


class ValuationService:
    """Blocking: call via asyncio.to_thread."""

    def __init__(self, session_factory, data_service, erp: Decimal = DEFAULT_ERP) -> None:
        self.session_factory = session_factory
        self.data = data_service        # services.fundamentals.ValuationDataService
        self.erp = erp

    def latest(self, tg_id: int, symbol: str):
        from sqlalchemy import select

        from app.db.models import Valuation

        with self.session_factory() as s:
            return s.scalars(select(Valuation).where(
                Valuation.tg_id == tg_id, Valuation.symbol == symbol.upper())
                .order_by(Valuation.version.desc())).first()

    def value(self, tg_id: int, symbol: str,
              new_override: tuple[str, Decimal] | None = None) -> ValuationOutcome:
        """Compute a DCF and store it as a new version.

        Overrides of the latest version are kept; `new_override` adds/replaces one.
        """
        from app.db.models import Valuation

        symbol = symbol.upper()
        prev = self.latest(tg_id, symbol)
        overrides: dict[str, Decimal] = {}
        if prev is not None:
            overrides = {k: D(v) for k, v in
                         json.loads(prev.assumptions_json).get("overrides", {}).items()}
        if new_override is not None:
            overrides[new_override[0]] = D(new_override[1])

        inp = self.data.inputs(tg_id, symbol)
        beta = D(str(round(inp.beta.adjusted, 4))) if inp.beta else None
        a, base, notes = default_assumptions(inp.fundamentals, inp.rf, beta, inp.price,
                                             erp=self.erp)
        notes = list(inp.notes) + notes
        a = apply_overrides(a, overrides)
        result = run_dcf(a, base)
        table = sensitivity(a, base)
        implied = implied_growth(a, base, inp.price)
        version = (prev.version + 1) if prev is not None else 1
        with self.session_factory() as s:
            s.add(Valuation(tg_id=tg_id, symbol=symbol, version=version,
                            assumptions_json=json.dumps({
                                "overrides": {k: str(v) for k, v in overrides.items()},
                                "resolved": a.to_json(), "rf_source": inp.rf_source,
                                "beta_weeks": inp.beta.n_weeks if inp.beta else None,
                                "base_year": base.year}),
                            result_json=json.dumps({
                                **result.to_json(),
                                "implied_growth": None if implied is None else str(implied),
                                "current_price": None if inp.price is None else str(inp.price)})))
            s.commit()
        return ValuationOutcome(symbol, version, result, table, inp.price, overrides, notes,
                                implied)
