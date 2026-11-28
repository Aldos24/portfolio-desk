"""Parser router.

PARSER_MODE=rules  -> regex rules only (the system must work without any LLM).
PARSER_MODE=hybrid -> rules first; the LLM is asked only when rules return Unknown.
Every result is validated by the pydantic schemas. A missing required field becomes
a clarifying question (Clarify) instead of a guess.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import TypeAdapter, ValidationError

from app.core.parser import rules
from app.core.parser.schemas import MISSING_ERROR_TYPES, Clarify, Intent, Unknown

log = logging.getLogger(__name__)

_INTENT = TypeAdapter(Intent)

UNKNOWN_HINT = (
    "Не понял. Примеры: «купи 10 AAPL», «продай 5 MSFT по 410», "
    "«купил вчера 20 NVDA по 120 комиссия 1», «buy $500 of SPY», «оцени MSFT», "
    "«MSFT wacc 9%», «лимит на бумагу 25%», «отчёт за неделю»."
)

_SIDE_RU = {"buy": "купить", "sell": "продать"}


@dataclass(frozen=True)
class ParseResult:
    intent: Any | None = None          # one of the Intent models (Unknown included)
    clarify: Clarify | None = None
    source: Literal["rules", "llm"] = "rules"

    @property
    def ok(self) -> bool:
        return self.intent is not None and self.intent.intent != "unknown"


def _question(intent: str, field: str, raw: dict[str, Any]) -> str:
    sym = raw.get("symbol")
    sym_s = str(sym).upper() if sym else "бумагу"
    if field == "symbol":
        return "Какую бумагу? Укажи тикер, например AAPL."
    if intent == "place_order":
        if field in ("qty", "notional"):
            verb = _SIDE_RU.get(raw.get("side"), "купить")
            return (f"Сколько {sym_s} {verb}? Укажи количество акций или сумму в $, "
                    f"например «10 {sym_s}» или «на $500».")
        if field == "limit_price":
            return f"По какой цене выставить лимитный ордер на {sym_s}?"
        if field == "side":
            return "Купить или продать?"
    if intent == "record_trade":
        if field == "price":
            return f"По какой цене прошла сделка с {sym_s}? Например: «по 120»."
        if field == "qty":
            return f"Сколько акций {sym_s} было в сделке?"
    if intent == "set_assumption":
        if field == "key":
            return "Какое допущение изменить: wacc, g, рост выручки, маржа, налог, erp или бета?"
        if field == "value":
            return "Какое значение поставить? Например, 9%."
    if intent == "set_limit":
        if field == "type":
            return "Лимит на одну бумагу или на сектор?"
        if field == "value":
            return "Какое значение лимита? Например, 25%."
    return f"Не хватает поля «{field}». Уточни, пожалуйста."


def _readable_error(e: dict[str, Any]) -> str:
    msg = e.get("msg", "")
    return msg.removeprefix("Value error, ")


def validate(raw: dict[str, Any], *, today: date | None = None,
             source: Literal["rules", "llm"] = "rules") -> ParseResult:
    """Validate a raw intent dict into an Intent / Clarify / Unknown."""
    ctx = {"today": today or date.today()}
    try:
        return ParseResult(intent=_INTENT.validate_python(raw, context=ctx), source=source)
    except ValidationError as exc:
        errors = exc.errors()
    intent = str(raw.get("intent", "unknown"))
    missing = []
    for e in errors:
        if e["type"] in MISSING_ERROR_TYPES:
            if e["type"] == "missing_size":
                missing.append("qty")
            elif e["type"] == "missing_limit_price":
                missing.append("limit_price")
            else:
                missing.append(str(e["loc"][-1]) if e["loc"] else "?")
    other = [e for e in errors if e["type"] not in MISSING_ERROR_TYPES]
    if missing and not other:
        partial = {k: v for k, v in raw.items() if k != "intent"}
        return ParseResult(
            clarify=Clarify(intent=intent, missing=missing,
                            question=_question(intent, missing[0], raw), partial=partial),
            source=source,
        )
    reason = "; ".join(_readable_error(e) for e in (other or errors))
    return ParseResult(intent=Unknown(reason=f"Некорректные данные: {reason}"), source=source)


def _num(d) -> str:
    s = format(d.normalize(), "f")
    return s


def _pct(d) -> str:
    return _num(d * 100) + "%"


_KEY_RU = {
    "wacc": "WACC", "terminal_growth": "терминальный рост g", "revenue_growth": "рост выручки",
    "ebit_margin": "EBIT-маржа", "tax_rate": "ставка налога", "erp": "ERP", "beta": "бета",
    "ronic": "RONIC",
}
_PERIOD_RU = {"day": "за день", "week": "за неделю", "all": "за всё время"}


def describe(intent) -> str:
    """Human-readable Russian summary of a validated intent (numbers are only formatted)."""
    kind = intent.intent
    if kind == "place_order":
        side = "🟢 Покупка" if intent.side == "buy" else "🔴 Продажа"
        size = (f"{_num(intent.qty)} {intent.symbol}" if intent.qty is not None
                else f"{intent.symbol} на ${_num(intent.notional)}")
        how = (f"лимитный ордер по ${_num(intent.limit_price)}" if intent.type == "limit"
               else "рыночный ордер")
        return f"{side}: {size}, {how}"
    if kind == "record_trade":
        side = "покупка" if intent.side == "buy" else "продажа"
        when = f", дата {intent.date:%d.%m.%Y}" if intent.date else ""
        fees = f", комиссия ${_num(intent.fees)}" if intent.fees else ""
        return (f"📝 Внешняя сделка ({side}): {_num(intent.qty)} {intent.symbol} "
                f"по ${_num(intent.price)}{fees}{when}")
    if kind == "value_company":
        return f"📊 Оценка компании {intent.symbol} (DCF)"
    if kind == "set_assumption":
        val = _num(intent.value) if intent.key == "beta" else _pct(intent.value)
        return f"⚙️ {intent.symbol}: {_KEY_RU[intent.key]} = {val}"
    if kind == "set_limit":
        target = "на одну бумагу" if intent.type == "position_weight" else "на сектор"
        mode = "жёсткий" if intent.hard else "мягкий"
        return f"🛡 Лимит {target}: {_pct(intent.value)} ({mode})"
    if kind == "report":
        return f"🧾 Отчёт {_PERIOD_RU[intent.period]}"
    return "Не понял"


class ParserRouter:
    def __init__(self, mode: Literal["rules", "hybrid"] = "rules", llm=None) -> None:
        self.mode = mode
        self.llm = llm if mode == "hybrid" else None

    @classmethod
    def from_settings(cls, settings) -> "ParserRouter":
        llm = None
        if settings.parser_mode == "hybrid":
            from app.core.parser.llm import LLMParser

            llm = LLMParser.from_settings(settings)
            if llm is None:
                log.warning("PARSER_MODE=hybrid but LLM is not configured: rules only")
        return cls(settings.parser_mode, llm)

    def parse(self, text: str, *, today: date | None = None) -> ParseResult:
        raw = rules.parse(text)
        if raw.get("intent") != "unknown":
            return validate(raw, today=today, source="rules")
        if self.llm is not None:
            llm_raw = self.llm.parse(text)
            if llm_raw is not None:
                return validate(llm_raw, today=today, source="llm")
        return ParseResult(intent=Unknown(reason=raw.get("reason", "")), source="rules")

    async def aparse(self, text: str, *, today: date | None = None) -> ParseResult:
        """Non-blocking variant for bot handlers (the LLM call is synchronous)."""
        return await asyncio.to_thread(self.parse, text, today=today)
