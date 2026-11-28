"""Portfolio reports: value, realized/unrealized P&L, return vs SPY, Sharpe, top positions, chart.

Returns are time-weighted: the return of day t uses the holdings at the end of day t-1,
so buying more shares (a cash flow) is not counted as performance.
Sharpe = mean(r_t - rf/252) / std(r_t, ddof=1) * sqrt(252).
"""
from __future__ import annotations

import io
import logging
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from app.services import ledger

log = logging.getLogger(__name__)

ZERO = Decimal("0")
TRADING_DAYS = 252
BENCHMARK = "SPY"
PERIODS = ("day", "week", "all")
PERIOD_TITLES = {"day": "за день", "week": "за неделю", "all": "за всё время"}
PERIOD_DAYS = {"day": 1, "week": 7}


def money(x) -> str:
    v = float(x)
    return ("-" if v < 0 else "") + f"${abs(v):,.2f}"


def signed_money(x) -> str:
    return ("+" if float(x) > 0 else "") + money(x)


def pct(x, signed: bool = True) -> str:
    v = float(x) * 100
    return (f"{v:+.2f}%" if signed else f"{v:.2f}%")


# ---------------------------------------------------------------------------
# Pure math
# ---------------------------------------------------------------------------

def sharpe_ratio(returns: Sequence[float], rf_annual: float = 0.0,
                 periods: int = TRADING_DAYS) -> float | None:
    r = np.asarray(list(returns), dtype=float)
    if len(r) < 2:
        return None
    excess = r - rf_annual / periods
    sd = excess.std(ddof=1)
    if sd == 0:
        return None
    return float(excess.mean() / sd * math.sqrt(periods))


def cumulative_return(returns: Sequence[float]) -> float:
    return float(np.prod([1 + x for x in returns]) - 1) if len(returns) else 0.0


@dataclass(frozen=True)
class TradeRow:
    day: date
    side: str
    symbol: str
    qty: Decimal
    price: Decimal
    fees: Decimal = ZERO


def realized_by_trade(trades: Iterable[TradeRow]) -> list[tuple[date, Decimal]]:
    """Realized P&L of each trade (0 for buys), replayed with the ledger's avg-cost rules."""
    positions: dict[str, ledger.PositionState] = {}
    out = []
    for t in trades:
        res = ledger.apply_trade(positions.get(t.symbol),
                                 ledger.TradeInput(t.side, t.symbol, t.qty, t.price, t.fees))
        positions[t.symbol] = res.position
        out.append((t.day, res.realized_pnl))
    return out


def holdings_by_day(trades: Sequence[TradeRow], days: Sequence[date]) -> list[dict[str, Decimal]]:
    """Holdings at the end of each day (trades dated <= day applied)."""
    out, h, i = [], {}, 0
    trades = sorted(trades, key=lambda t: t.day)
    for d in days:
        while i < len(trades) and trades[i].day <= d:
            t = trades[i]
            q = h.get(t.symbol, ZERO) + (t.qty if t.side == "buy" else -t.qty)
            h[t.symbol] = q
            i += 1
        out.append({s: q for s, q in h.items() if q > 0})
    return out


def _price(closes: Mapping[str, Mapping[date, float]], sym: str, d: date) -> float | None:
    series = closes.get(sym) or {}
    if d in series:
        return series[d]
    prior = [x for x in series if x <= d]
    return series[max(prior)] if prior else None


def value_series(trades: Sequence[TradeRow], closes: Mapping[str, Mapping[date, float]],
                 days: Sequence[date]) -> tuple[list[date], list[float], list[float]]:
    """(days, value of end-of-day holdings, time-weighted daily returns).

    returns[k] is the return from days[k] to days[k+1] of the holdings at days[k].
    """
    hold = holdings_by_day(trades, days)
    vals, rets, used = [], [], []
    for k, d in enumerate(days):
        if not hold[k]:
            continue
        v = 0.0
        for s, q in hold[k].items():
            p = _price(closes, s, d)
            if p is None:
                break
            v += float(q) * p
        else:
            used.append(d)
            vals.append(v)
            if k > 0 and hold[k - 1]:
                prev_h = hold[k - 1]
                num = den = 0.0
                for s, q in prev_h.items():
                    p0, p1 = _price(closes, s, days[k - 1]), _price(closes, s, d)
                    if p0 is None or p1 is None:
                        break
                    num += float(q) * p1
                    den += float(q) * p0
                else:
                    if den > 0:
                        rets.append(num / den - 1)
    return used, vals, rets


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

@dataclass
class TopPosition:
    symbol: str
    qty: Decimal
    value: Decimal
    weight: Decimal
    unrealized: Decimal


@dataclass
class PortfolioReport:
    period: str
    start: date | None
    end: date | None
    positions_value: Decimal
    cash: Decimal
    realized: Decimal
    realized_total: Decimal
    unrealized: Decimal
    ret: float | None
    spy_ret: float | None
    sharpe: float | None
    rf: Decimal
    rf_source: str
    n_returns: int
    top: list[TopPosition]
    chart_days: list[date] = field(default_factory=list)
    chart_values: list[float] = field(default_factory=list)
    chart_spy: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    split: dict = field(default_factory=dict)

    @property
    def total(self) -> Decimal:
        return self.positions_value + self.cash


def build_portfolio_report(period: str, trades: Sequence[TradeRow],
                           positions: Mapping[str, ledger.PositionState],
                           closes: Mapping[str, Mapping[date, float]], cash: Decimal,
                           rf: Decimal, rf_source: str, today: date, top_n: int = 5
                           ) -> PortfolioReport:
    if period not in PERIODS:
        raise ValueError(f"unknown period {period}")
    # trading calendar = benchmark dates (fallback: union of all dates)
    cal = sorted(closes.get(BENCHMARK) or set().union(*[set(v) for v in closes.values()] or [set()]))
    first_trade = min((t.day for t in trades), default=None)
    if first_trade is not None:
        cal = [d for d in cal if d >= first_trade]
    if period in PERIOD_DAYS and cal:
        cutoff = today - timedelta(days=PERIOD_DAYS[period])
        before = [d for d in cal if d <= cutoff]
        start_day = before[-1] if before else cal[0]   # include the close before the window
        if period == "day":
            start_day = cal[-2] if len(cal) >= 2 else cal[0]
        cal = [d for d in cal if d >= start_day]

    days, values, rets = value_series(trades, closes, cal)
    start, end = (days[0], days[-1]) if days else (None, None)

    # benchmark over the same dates
    spy_ret, spy_line = None, []
    spy = closes.get(BENCHMARK) or {}
    if days and days[0] in spy and days[-1] in spy and len(days) >= 2:
        spy_ret = spy[days[-1]] / spy[days[0]] - 1
        spy_line = [spy[d] / spy[days[0]] * values[0] if d in spy else float("nan") for d in days]

    # P&L
    per_trade = realized_by_trade(trades)
    realized_total = sum((r for _, r in per_trade), ZERO)
    realized = realized_total if start is None or period == "all" else \
        sum((r for d, r in per_trade if d > start), ZERO)

    pos_value, unreal, top = ZERO, ZERO, []
    for sym, p in positions.items():
        if p.is_flat:
            continue
        last = _price(closes, sym, today)
        price = Decimal(str(last)) if last is not None else p.avg_cost
        mv = p.qty * price
        pos_value += mv
        u = (price - p.avg_cost) * p.qty
        unreal += u
        top.append(TopPosition(sym, p.qty, mv, ZERO, u))
    total = pos_value + cash
    for t in top:
        t.weight = t.value / total if total > 0 else ZERO
    top.sort(key=lambda t: -t.value)

    rep = PortfolioReport(
        period=period, start=start, end=end, positions_value=pos_value, cash=cash,
        realized=realized, realized_total=realized_total, unrealized=unreal,
        ret=cumulative_return(rets) if rets else None, spy_ret=spy_ret,
        sharpe=sharpe_ratio(rets, float(rf)), rf=rf, rf_source=rf_source,
        n_returns=len(rets), top=top[:top_n],
        chart_days=days, chart_values=values, chart_spy=spy_line,
    )
    last_close = max(closes.get(BENCHMARK) or {}, default=None)
    if not trades:
        rep.notes.append("Сделок ещё нет.")
    elif not rets and first_trade is not None and last_close is not None \
            and first_trade >= last_close:
        rep.notes.append("Сделки свежее последнего закрытия рынка — доходность, Sharpe и график "
                         "появятся после следующих торговых дней. Для истории можно внести "
                         "прошлые сделки: «купил 25.11.2026 10 AAPL по 230».")
    elif not rets:
        rep.notes.append("Мало истории цен — доходность и Sharpe не считаю.")
    elif rep.sharpe is None:
        rep.notes.append("Для Sharpe нужно минимум 2 дневные доходности.")
    return rep


def report_text(rep: PortfolioReport) -> str:
    span = f" ({rep.start:%d.%m}–{rep.end:%d.%m})" if rep.start and rep.end else ""
    lines = [f"🧾 Отчёт {PERIOD_TITLES[rep.period]}{span}",
             f"Стоимость: {money(rep.total)} (позиции {money(rep.positions_value)}, "
             f"кэш {money(rep.cash)})",
             *([_split_header(rep)] if rep.split else []),
             f"P&L: реализованный {signed_money(rep.realized)}"
             + (f" (всего {signed_money(rep.realized_total)})" if rep.period != "all" else "")
             + f" · нереализованный {signed_money(rep.unrealized)}"]
    if rep.ret is not None:
        line = f"Доходность: {pct(rep.ret)}"
        if rep.spy_ret is not None:
            diff = (rep.ret - rep.spy_ret) * 100
            line += f" · SPY: {pct(rep.spy_ret)} · разница {diff:+.2f} п.п."
        lines.append(line)
    if rep.sharpe is not None:
        lines.append(f"Sharpe (годовой, rf {pct(rep.rf, signed=False)} — {rep.rf_source}): "
                     f"{rep.sharpe:.2f} · {rep.n_returns} дн.")
    if rep.top:
        lines.append("Топ позиций:")
        for i, t in enumerate(rep.top, 1):
            ext = " (внешн.)" if rep.split.get(t.symbol, (0, 0))[1] > 0 else ""
            lines.append(f"{i}. {t.symbol}{ext} — {money(t.value)} ({float(t.weight) * 100:.1f}%), "
                         f"P&L {signed_money(t.unrealized)}")
    lines.extend("ℹ️ " + n for n in rep.notes)
    return "\n".join(lines)


def _split_header(rep: PortfolioReport) -> str:
    from app.services.risk import split_lines

    prices = {t.symbol: (t.value / t.qty if t.qty else ZERO) for t in rep.top}
    return split_lines(rep.split, prices, rep.cash)[0]


def render_chart(rep: PortfolioReport) -> bytes | None:
    """PNG of portfolio value (and SPY rebased to the same start), or None if < 2 points."""
    if len(rep.chart_values) < 2:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4), dpi=110)
    try:
        ax.plot(rep.chart_days, rep.chart_values, label="Портфель", linewidth=2)
        if rep.chart_spy:
            ax.plot(rep.chart_days, rep.chart_spy, label="SPY (с той же базы)",
                    linestyle="--", linewidth=1.2)
        ax.set_title(f"Стоимость портфеля {PERIOD_TITLES[rep.period]}")
        ax.set_ylabel("USD")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.autofmt_xdate()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        return buf.getvalue()
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class ReportService:
    """Blocking: call via asyncio.to_thread."""

    def __init__(self, session_factory, risk_service, rf_provider: Callable[[], tuple[Decimal, str]],
                 today: Callable[[], date] = date.today) -> None:
        self.session_factory = session_factory
        self.risk = risk_service          # for the price cache, broker access and cash
        self.rf_provider = rf_provider
        self.today = today

    def trades(self, tg_id: int) -> list[TradeRow]:
        from sqlalchemy import select

        from app.db.models import Trade

        with self.session_factory() as s:
            rows = s.scalars(select(Trade).where(Trade.tg_id == tg_id)
                             .order_by(Trade.ts, Trade.id)).all()
        return [TradeRow(r.ts.date(), r.side, r.symbol, r.qty, r.price, r.fees) for r in rows]

    def report(self, tg_id: int, period: str = "day") -> PortfolioReport:
        trades = self.trades(tg_id)
        with self.session_factory() as s:
            positions = ledger.load_positions(s, tg_id)
        broker = self.risk._broker(tg_id)
        symbols = sorted({t.symbol for t in trades} | {BENCHMARK})
        closes = self.risk.closes(symbols, broker) if trades else {}
        cash = ZERO
        if broker is not None:
            try:
                cash = broker.account().cash
            except Exception as exc:
                log.info("report: cash unavailable (%r)", exc)
        rf, source = self.rf_provider()
        rep = build_portfolio_report(period, trades, positions, closes, cash, rf, source,
                                     self.today())
        from app.services.risk import source_split
        rep.split = source_split(self.session_factory, tg_id)
        if broker is None and trades:
            rep.notes.append("Счёт Alpaca не подключён: история цен недоступна, "
                             "оценка по средней цене покупки.")
        return rep

    def active_users(self) -> list[int]:
        """Users with trades (for the scheduled daily report)."""
        from sqlalchemy import select

        from app.db.models import Trade

        with self.session_factory() as s:
            return sorted(set(s.scalars(select(Trade.tg_id).distinct())))
