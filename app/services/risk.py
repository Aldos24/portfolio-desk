"""Risk engine: weights, sector concentration, historical VaR/CVaR, max drawdown, limits.

Pure functions first (tested on hand examples), then RiskService that wires the DB
(positions, limits, prices cache), Alpaca daily bars and SEC sectors.

Conventions:
- weights are fractions of TOTAL portfolio value (positions + cash);
- VaR/CVaR are positive fractions of portfolio value (a loss), 1-day horizon;
- historical VaR at level c over n returns: k = ceil(n * (1 - c)),
  VaR = -(k-th worst return), CVaR = -mean(k worst returns).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

log = logging.getLogger(__name__)

ZERO = Decimal("0")
VAR_LEVEL = 0.95
HISTORY_DAYS = 250
MIN_RETURNS = 30

LIMIT_TYPES = ("position_weight", "sector_weight")
LIMIT_TITLES = {"position_weight": "вес одной бумаги", "sector_weight": "вес сектора"}

# post-trade: Risk speaks only if a metric moved more than this, or a limit is breached
VAR_CHANGE_THRESHOLD = 0.005      # 0.5 p.p. of portfolio
WEIGHT_CHANGE_THRESHOLD = 0.05    # 5 p.p.


def pct(x) -> str:
    return f"{float(x) * 100:.1f}%"


def money(x) -> str:
    return f"${float(x):,.2f}"


# ---------------------------------------------------------------------------
# Decisions and limits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskDecision:
    ok: bool = True                   # False = hard limit breached, order must be blocked
    warnings: tuple[str, ...] = ()    # soft-limit warnings shown in the confirmation
    reasons: tuple[str, ...] = field(default=())  # why it was blocked (when ok is False)


@dataclass(frozen=True)
class LimitRule:
    type: str
    value: Decimal
    hard: bool

    def describe(self) -> str:
        kind = "жёсткий" if self.hard else "мягкий"
        return f"{LIMIT_TITLES.get(self.type, self.type)}: {pct(self.value)} ({kind})"


DEFAULT_LIMITS = (
    LimitRule("position_weight", Decimal("0.25"), False),
    LimitRule("position_weight", Decimal("0.35"), True),
    LimitRule("sector_weight", Decimal("0.50"), False),
)


def effective_limits(user_rules: Iterable[LimitRule],
                     defaults: Iterable[LimitRule] = DEFAULT_LIMITS) -> list[LimitRule]:
    """User rules replace defaults with the same (type, hard)."""
    merged = {(r.type, r.hard): r for r in defaults}
    for r in user_rules:
        merged[(r.type, r.hard)] = r
    return sorted(merged.values(), key=lambda r: (LIMIT_TYPES.index(r.type)
                                                  if r.type in LIMIT_TYPES else 99, r.hard))


# ---------------------------------------------------------------------------
# Portfolio state and simulation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PortfolioState:
    holdings: Mapping[str, Decimal]          # symbol -> qty (no shorts)
    prices: Mapping[str, Decimal]            # symbol -> last price
    cash: Decimal = ZERO

    def market_value(self, symbol: str) -> Decimal:
        return self.holdings.get(symbol, ZERO) * self.prices.get(symbol, ZERO)

    @property
    def positions_value(self) -> Decimal:
        return sum((self.market_value(s) for s, q in self.holdings.items() if q > 0), ZERO)

    @property
    def value(self) -> Decimal:
        return self.positions_value + self.cash

    def weights(self) -> dict[str, Decimal]:
        total = self.value
        if total <= 0:
            return {}
        return {s: self.market_value(s) / total for s, q in self.holdings.items() if q > 0}


@dataclass(frozen=True)
class OrderImpact:
    symbol: str
    side: str                       # buy | sell
    price: Decimal                  # expected execution price
    qty: Decimal | None = None
    notional: Decimal | None = None

    @property
    def delta_qty(self) -> Decimal:
        if self.qty is not None:
            return self.qty
        return self.notional / self.price


def simulate(state: PortfolioState, order: OrderImpact) -> PortfolioState:
    """Portfolio right after the order fills at order.price (cash moves by qty*price)."""
    dq = order.delta_qty
    holdings = dict(state.holdings)
    prices = dict(state.prices)
    prices[order.symbol] = order.price
    q0 = holdings.get(order.symbol, ZERO)
    if order.side == "buy":
        holdings[order.symbol] = q0 + dq
        cash = state.cash - dq * order.price
    else:
        holdings[order.symbol] = max(q0 - dq, ZERO)
        cash = state.cash + min(dq, q0) * order.price
    return PortfolioState(holdings, prices, cash)


def sector_weights(weights: Mapping[str, Decimal], sector_of: Mapping[str, str]) -> dict[str, Decimal]:
    out: dict[str, Decimal] = {}
    for sym, w in weights.items():
        sec = sector_of.get(sym, "Прочее / фонды")
        out[sec] = out.get(sec, ZERO) + w
    return out


@dataclass(frozen=True)
class Breach:
    rule: LimitRule
    name: str          # symbol or sector
    weight: Decimal

    def text(self, after_trade: bool = False) -> str:
        when = "после сделки " if after_trade else ""
        kind = "жёсткий" if self.rule.hard else "мягкий"
        what = "сектор " if self.rule.type == "sector_weight" else ""
        return (f"{what}{self.name}: вес {when}{pct(self.weight)} > {kind} лимит "
                f"{pct(self.rule.value)}")


def find_breaches(state: PortfolioState, limits: Iterable[LimitRule],
                  sector_of: Mapping[str, str]) -> list[Breach]:
    w = state.weights()
    sw = sector_weights(w, sector_of)
    out = []
    for rule in limits:
        source = w if rule.type == "position_weight" else sw if rule.type == "sector_weight" else {}
        for name, weight in source.items():
            if weight > rule.value:
                out.append(Breach(rule, name, weight))
    return out


def pre_trade_check(portfolio: PortfolioState | None, order,
                    limits: Iterable[LimitRule] | None = None,
                    sector_of: Mapping[str, str] | None = None) -> RiskDecision:
    """Simulate the portfolio after `order` and compare with limits.

    Only breaches the trade creates or worsens count: selling a concentrated position
    is never blocked. hard -> block with explanation, soft -> warning.
    `order` is an OrderImpact (or None -> nothing to check).
    """
    if portfolio is None or order is None or not isinstance(order, OrderImpact):
        return RiskDecision()
    limits = list(DEFAULT_LIMITS if limits is None else limits)
    sector_of = sector_of or {}
    before = portfolio
    after = simulate(before, order)
    w_before = before.weights()
    sw_before = sector_weights(w_before, sector_of)

    hard, soft = [], []
    for b in find_breaches(after, limits, sector_of):
        prev = (w_before if b.rule.type == "position_weight" else sw_before).get(b.name, ZERO)
        if b.weight <= prev:
            continue      # not caused / not worsened by this trade
        (hard if b.rule.hard else soft).append(b.text(after_trade=True))
    # a hard breach also exceeds the matching soft limit: don't repeat it as a warning
    soft = [s for s in soft if not any(s.split(":")[0] == h.split(":")[0] for h in hard)]
    if hard:
        return RiskDecision(ok=False, warnings=tuple(soft),
                            reasons=tuple("Риск-лимит: " + h for h in hard))
    return RiskDecision(ok=True, warnings=tuple("Риск: " + s for s in soft))


# ---------------------------------------------------------------------------
# Historical risk metrics (float statistics on price history)
# ---------------------------------------------------------------------------

def historical_var_cvar(returns: Sequence[float], level: float = VAR_LEVEL) -> tuple[float, float]:
    r = np.sort(np.asarray(list(returns), dtype=float))
    n = len(r)
    if n == 0:
        raise ValueError("no returns")
    k = max(1, math.ceil(round(n * (1 - level), 9)))
    return float(-r[k - 1]), float(-r[:k].mean())


def max_drawdown(values: Sequence[float]) -> float:
    v = np.asarray(list(values), dtype=float)
    if len(v) == 0:
        return 0.0
    peak = np.maximum.accumulate(v)
    return float(np.max(1 - v / peak))


def portfolio_values(closes: Mapping[str, Mapping[date, float]], holdings: Mapping[str, Decimal],
                     cash: Decimal = ZERO) -> list[float]:
    """Value of TODAY's holdings over history: V_t = sum(q_i * P_i,t) + cash.

    Only dates where every held symbol has a close are used.
    """
    held = [s for s, q in holdings.items() if q > 0]
    if not held:
        return []
    dates = set.intersection(*(set(closes.get(s, {})) for s in held))
    out = []
    for d in sorted(dates):
        out.append(sum(float(holdings[s]) * float(closes[s][d]) for s in held) + float(cash))
    return out


def simple_returns(values: Sequence[float]) -> list[float]:
    v = np.asarray(list(values), dtype=float)
    if len(v) < 2:
        return []
    return list(v[1:] / v[:-1] - 1)


@dataclass
class RiskReport:
    value: Decimal
    cash: Decimal
    weights: dict[str, Decimal]
    sectors: dict[str, Decimal]
    sector_of: dict[str, str]
    limits: list[LimitRule]
    breaches: list[Breach]
    var: float | None = None
    cvar: float | None = None
    max_dd: float | None = None
    n_returns: int = 0
    notes: list[str] = field(default_factory=list)
    split: dict[str, tuple[Decimal, Decimal]] = field(default_factory=dict)
    prices: dict[str, Decimal] = field(default_factory=dict)

    @property
    def var_usd(self) -> Decimal | None:
        return None if self.var is None else self.value * Decimal(str(self.var))

    @property
    def cvar_usd(self) -> Decimal | None:
        return None if self.cvar is None else self.value * Decimal(str(self.cvar))


def build_report(state: PortfolioState, closes: Mapping[str, Mapping[date, float]],
                 limits: list[LimitRule], sector_of: Mapping[str, str]) -> RiskReport:
    w = state.weights()
    rep = RiskReport(value=state.value, cash=state.cash, weights=w,
                     sectors=sector_weights(w, sector_of), sector_of=dict(sector_of),
                     limits=limits, breaches=find_breaches(state, limits, sector_of))
    values = portfolio_values(closes, state.holdings, state.cash)[-(HISTORY_DAYS + 1):]
    rets = simple_returns(values)
    rep.n_returns = len(rets)
    if len(rets) >= MIN_RETURNS:
        rep.var, rep.cvar = historical_var_cvar(rets)
        rep.max_dd = max_drawdown(values)
    elif w:
        rep.notes.append(f"Мало истории цен ({len(rets)} дн.) — VaR не считаю.")
    return rep


def source_split(session_factory, tg_id: int) -> dict[str, tuple[Decimal, Decimal]]:
    """{symbol: (qty from the bot's Alpaca fills, qty from manual/external trades)}."""
    from sqlalchemy import select

    from app.db.models import Trade

    out: dict[str, list[Decimal]] = {}
    with session_factory() as s:
        for t in s.scalars(select(Trade).where(Trade.tg_id == tg_id)):
            sign = 1 if t.side == "buy" else -1
            pair = out.setdefault(t.symbol, [ZERO, ZERO])
            pair[0 if t.source == "alpaca" else 1] += sign * t.qty
    return {sym: (max(a, ZERO), max(m, ZERO)) for sym, (a, m) in out.items()}


def split_lines(split: Mapping[str, tuple[Decimal, Decimal]], prices: Mapping[str, Decimal],
                cash: Decimal) -> tuple[str, set[str]]:
    """Header line 'Alpaca ... + external ...' and the set of symbols held externally."""
    alpaca_v = sum((q * prices.get(s, ZERO) for s, (q, _) in split.items()), ZERO)
    ext_v = sum((m * prices.get(s, ZERO) for s, (_, m) in split.items()), ZERO)
    external = {s for s, (_, m) in split.items() if m > 0}
    line = f"Счёт Alpaca: позиции {money(alpaca_v)} + кэш {money(cash)}"
    if ext_v > 0:
        line += f" · внешние позиции (ручной учёт, не в Alpaca): {money(ext_v)}"
    return line, external


def report_text(rep: RiskReport) -> str:
    lines = ["🛡 Риск-сводка"]
    if not rep.weights:
        lines.append("Позиций нет — рисковать нечем.")
    lines.append(f"Стоимость: {money(rep.value)}")
    external: set[str] = set()
    if rep.split:
        header, external = split_lines(rep.split, rep.prices, rep.cash)
        lines.append(header)
    else:
        lines.append(f"Кэш: {money(rep.cash)}")
    breached = {b.name for b in rep.breaches}
    if rep.weights:
        lines.append("Веса: " + ", ".join(
            f"{s} {pct(w)}{' (внешн.)' if s in external else ''}{' ⚠️' if s in breached else ''}"
            for s, w in sorted(rep.weights.items(), key=lambda kv: -kv[1])))
        lines.append("Сектора: " + ", ".join(
            f"{s} {pct(w)}{' ⚠️' if s in breached else ''}"
            for s, w in sorted(rep.sectors.items(), key=lambda kv: -kv[1])))
    if rep.var is not None:
        lines.append(f"VaR 95% 1д: {pct(rep.var)} ({money(rep.var_usd)}) · "
                     f"CVaR: {pct(rep.cvar)} ({money(rep.cvar_usd)})")
        lines.append(f"Макс. просадка текущего портфеля: {pct(rep.max_dd)} "
                     f"(история {rep.n_returns} дн.)")
    lines.extend("ℹ️ " + n for n in rep.notes)
    if rep.breaches:
        lines.append("Нарушения лимитов:")
        lines.extend(("⛔ " if b.rule.hard else "⚠️ ") + b.text() for b in rep.breaches)
    elif rep.weights:
        lines.append("Лимиты: всё в норме ✅")
    return "\n".join(lines)


def limits_text(limits: Iterable[LimitRule]) -> str:
    return "🛡 Лимиты:\n" + "\n".join("• " + r.describe() for r in limits) + (
        "\n\nИзменить: «лимит на бумагу 30%», «жёсткий лимит на сектор 60%» "
        "или /setlimit на бумагу 30%")


# ---------------------------------------------------------------------------
# Service: DB + Alpaca + SEC
# ---------------------------------------------------------------------------

class RiskService:
    """Blocking methods: call via asyncio.to_thread."""

    def __init__(self, session_factory, broker_provider: Callable[[int], object] | None = None,
                 sector_lookup: Callable[[str], str] | None = None,
                 today: Callable[[], date] = date.today) -> None:
        self.session_factory = session_factory
        self.broker_provider = broker_provider
        self.sector_lookup = sector_lookup or (lambda sym: "Прочее / фонды")
        self.today = today
        self._sectors: dict[str, str] = {}
        self._last: dict[int, tuple[float | None, dict[str, Decimal]]] = {}

    # --- limits -------------------------------------------------------------------

    def get_limits(self, tg_id: int) -> list[LimitRule]:
        from sqlalchemy import select

        from app.db.models import Limit

        with self.session_factory() as s:
            rows = s.scalars(select(Limit).where(
                (Limit.tg_id == tg_id) | (Limit.tg_id.is_(None))).order_by(Limit.id)).all()
        globals_ = [LimitRule(r.type, r.value, r.hard) for r in rows if r.tg_id is None]
        users = [LimitRule(r.type, r.value, r.hard) for r in rows if r.tg_id is not None]
        return effective_limits(users, effective_limits(globals_))

    def set_limit(self, tg_id: int, type_: str, value: Decimal, hard: bool) -> LimitRule:
        from sqlalchemy import select

        from app.db.models import Limit

        if type_ not in LIMIT_TYPES:
            raise ValueError(f"unknown limit type {type_}")
        with self.session_factory() as s:
            row = s.scalars(select(Limit).where(Limit.tg_id == tg_id, Limit.type == type_,
                                                Limit.hard == hard)).first()
            if row is None:
                s.add(Limit(tg_id=tg_id, type=type_, value=value, hard=hard))
            else:
                row.value = value
            s.commit()
        return LimitRule(type_, value, hard)

    # --- sectors & prices -----------------------------------------------------------

    def sector(self, symbol: str) -> str:
        if symbol not in self._sectors:
            try:
                self._sectors[symbol] = self.sector_lookup(symbol)
            except Exception as exc:
                log.warning("sector lookup for %s failed: %r", symbol, exc)
                return "Прочее / фонды"
        return self._sectors[symbol]

    def _broker(self, tg_id: int):
        if self.broker_provider is None:
            return None
        try:
            return self.broker_provider(tg_id)
        except Exception as exc:   # NotConnected etc: risk still works on the ledger
            log.info("risk: no broker for %s (%r)", tg_id, exc)
            return None

    def closes(self, symbols: Sequence[str], broker,
               calendar_days: int | None = None) -> dict[str, dict[date, float]]:
        """Daily closes (default ~HISTORY_DAYS trading days), cached in the prices table."""
        from sqlalchemy import select

        from app.db.models import Price

        end = self.today()
        start = end - timedelta(days=calendar_days or int(HISTORY_DAYS * 1.5) + 10)
        out: dict[str, dict[date, float]] = {}
        stale = []
        with self.session_factory() as s:
            for sym in symbols:
                rows = s.scalars(select(Price).where(Price.symbol == sym, Price.date >= start)
                                 .order_by(Price.date)).all()
                out[sym] = {r.date: float(r.close) for r in rows}
                fresh = rows and (end - rows[-1].date).days <= 4 and \
                    (rows[0].date - start).days <= 10
                if not fresh:
                    stale.append(sym)
        if stale and broker is not None and hasattr(broker, "daily_closes"):
            try:
                fetched = broker.daily_closes(stale, start, end)
            except Exception as exc:
                log.warning("daily bars fetch failed: %r", exc)
                fetched = {}
            with self.session_factory() as s:
                for sym, bars in fetched.items():
                    for d, c in bars:
                        s.merge(Price(symbol=sym, date=d, close=c))
                        out.setdefault(sym, {})[d] = float(c)
                s.commit()
        return out

    def portfolio(self, tg_id: int, broker=None,
                  closes: Mapping[str, Mapping[date, float]] | None = None) -> PortfolioState:
        """Holdings from the local ledger (Alpaca fills + manual trades), cash from Alpaca,
        prices = last daily close (fallback: avg cost)."""
        from app.services.ledger import load_positions

        with self.session_factory() as s:
            positions = load_positions(s, tg_id)
        holdings = {sym: p.qty for sym, p in positions.items()}
        prices = {}
        for sym, p in positions.items():
            series = (closes or {}).get(sym) or {}
            prices[sym] = Decimal(str(series[max(series)])) if series else p.avg_cost
        cash = ZERO
        if broker is not None:
            try:
                cash = broker.account().cash
            except Exception as exc:
                log.info("risk: cash unavailable (%r)", exc)
        return PortfolioState(holdings, prices, cash)

    # --- pre-trade hook used by TradingService ---------------------------------------

    def pre_trade(self, tg_id: int, broker, intent, est_price: Decimal | None) -> RiskDecision:
        if est_price is None or est_price <= 0:
            return RiskDecision(warnings=("Риск: нет цены — лимиты не проверены.",))
        with self.session_factory() as s:
            from app.services.ledger import load_positions
            held = list(load_positions(s, tg_id))
        syms = sorted(set(held) | {intent.symbol})
        closes = self.closes(held, broker) if held else {}
        state = self.portfolio(tg_id, broker, closes)
        sector_of = {sym: self.sector(sym) for sym in syms}
        order = OrderImpact(intent.symbol, intent.side, est_price, intent.qty, intent.notional)
        return pre_trade_check(state, order, self.get_limits(tg_id), sector_of)

    # --- reports / post-trade ---------------------------------------------------------

    def report(self, tg_id: int) -> RiskReport:
        broker = self._broker(tg_id)
        with self.session_factory() as s:
            from app.services.ledger import load_positions
            held = list(load_positions(s, tg_id))
        closes = self.closes(held, broker) if held else {}
        state = self.portfolio(tg_id, broker, closes)
        sector_of = {sym: self.sector(sym) for sym in held}
        rep = build_report(state, closes, self.get_limits(tg_id), sector_of)
        rep.split = source_split(self.session_factory, tg_id)
        rep.prices = dict(state.prices)
        if broker is None and held:
            rep.notes.append("Счёт Alpaca не подключён: цены — по средней цене покупки, кэш = 0.")
        return rep

    def post_trade_message(self, tg_id: int) -> str | None:
        """Full report text if something worth saying happened, else None."""
        rep = self.report(tg_id)
        prev = self._last.get(tg_id)
        self._last[tg_id] = (rep.var, dict(rep.weights))
        if rep.breaches:
            return report_text(rep)
        prev_var, prev_w = prev or (None, {})   # first trade: compare with an empty portfolio
        if rep.var is not None and prev_var is not None and \
                abs(rep.var - prev_var) > VAR_CHANGE_THRESHOLD:
            return report_text(rep)
        for sym in set(prev_w) | set(rep.weights):
            if abs(float(rep.weights.get(sym, ZERO) - prev_w.get(sym, ZERO))) > WEIGHT_CHANGE_THRESHOLD:
                return report_text(rep)
        return None

    def remember(self, tg_id: int, rep: RiskReport) -> None:
        self._last[tg_id] = (rep.var, dict(rep.weights))


def make_sector_lookup(sec_client) -> Callable[[str], str]:
    from app.services.sectors import sector_for_sic

    def lookup(symbol: str) -> str:
        sic, _ = sec_client.sic_for(symbol)
        return sector_for_sic(sic)

    return lookup
