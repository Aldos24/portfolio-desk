"""Intent schemas: the only contract between parsers (rules / LLM) and the bots.

Parsers never compute numbers: they copy what the user wrote ("9%", "1,5", "вчера")
and these validators turn it into canonical values (Decimal fractions, dates).
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

_Date = date  # alias: RecordTrade has a field named "date"

SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9]{0,5}(\.[A-Z])?$")

# Error types the router turns into a clarifying question (not a refusal).
MISSING_ERROR_TYPES = {"missing", "missing_size", "missing_limit_price"}


def to_decimal(v: Any) -> Any:
    if v is None or isinstance(v, Decimal):
        return v
    if isinstance(v, bool):
        raise ValueError("expected a number")
    if isinstance(v, (int, float)):
        return Decimal(str(v))
    if isinstance(v, str):
        s = v.strip().replace("$", "").replace(" ", "").replace(" ", "")
        s = s.replace(",", ".")
        try:
            return Decimal(s)
        except InvalidOperation:
            raise ValueError(f"not a number: {v!r}") from None
    return v


def to_fraction(v: Any) -> Any:
    """'9%' -> 0.09; 9 -> 0.09; 0.09 -> 0.09 (values > 1 are read as percent)."""
    if v is None:
        return v
    if isinstance(v, str) and v.strip().endswith("%"):
        return to_decimal(v.strip()[:-1]) / 100
    d = to_decimal(v)
    if isinstance(d, Decimal) and d > 1:
        return d / 100
    return d


def to_symbol(v: Any) -> Any:
    if isinstance(v, str):
        s = v.strip().lstrip("$").upper()
        if not SYMBOL_RE.match(s):
            raise ValueError(f"invalid ticker: {v!r}")
        return s
    return v


Num = Annotated[Decimal, BeforeValidator(to_decimal)]
Fraction = Annotated[Decimal, BeforeValidator(to_fraction)]
Symbol = Annotated[str, BeforeValidator(to_symbol)]
Side = Literal["buy", "sell"]

_REL_DAYS = {
    "сегодня": 0, "today": 0,
    "вчера": 1, "yesterday": 1,
    "позавчера": 2,
}


def parse_trade_date(v: Any, today: date) -> Any:
    if v is None or isinstance(v, date):
        return v
    if not isinstance(v, str):
        return v
    s = v.strip().lower()
    if s in _REL_DAYS:
        return today - timedelta(days=_REL_DAYS[s])
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d.%m.%y", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    m = re.fullmatch(r"(\d{1,2})\.(\d{1,2})", s)  # dd.mm -> this year (or last, if in future)
    if m:
        d = date(today.year, int(m.group(2)), int(m.group(1)))
        return d if d <= today else d.replace(year=today.year - 1)
    raise ValueError(f"не понял дату: {v!r}")


class _Intent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PlaceOrder(_Intent):
    """Send an order to Alpaca (paper)."""

    intent: Literal["place_order"] = "place_order"
    side: Side
    symbol: Symbol
    qty: Num | None = Field(default=None, gt=0, description="number of shares")
    notional: Num | None = Field(default=None, gt=0, description="order size in USD")
    type: Literal["market", "limit"] = "market"
    limit_price: Num | None = Field(default=None, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _infer_type(cls, data: Any) -> Any:
        # a price without an explicit type means a limit order
        if isinstance(data, dict) and data.get("limit_price") is not None and not data.get("type"):
            data = {**data, "type": "limit"}
        return data

    @model_validator(mode="after")
    def _check(self) -> "PlaceOrder":
        if self.qty is None and self.notional is None:
            raise PydanticCustomError("missing_size", "qty or notional is required")
        if self.qty is not None and self.notional is not None:
            raise ValueError("укажи либо количество, либо сумму, но не оба")
        if self.type == "limit" and self.limit_price is None:
            raise PydanticCustomError("missing_limit_price", "limit_price is required")
        if self.type == "market" and self.limit_price is not None:
            raise ValueError("у рыночного ордера не бывает цены")
        if self.notional is not None and self.type != "market":
            raise ValueError("ордер на сумму в $ может быть только рыночным")
        return self


class RecordTrade(_Intent):
    """Record an external trade (source=manual), no Alpaca call."""

    intent: Literal["record_trade"] = "record_trade"
    side: Side
    symbol: Symbol
    qty: Num = Field(gt=0)
    price: Num = Field(gt=0)
    fees: Num = Field(default=Decimal("0"), ge=0)
    date: _Date | None = Field(default=None, description="trade date; 'вчера', '2026-11-27', '27.11'")

    @field_validator("date", mode="before")
    @classmethod
    def _date(cls, v: Any, info: ValidationInfo) -> Any:
        today = (info.context or {}).get("today") or date.today()
        d = parse_trade_date(v, today)
        if isinstance(d, date) and d > today:
            raise ValueError("дата сделки в будущем")
        return d


class ValueCompany(_Intent):
    """DCF valuation of a company."""

    intent: Literal["value_company"] = "value_company"
    symbol: Symbol


ASSUMPTION_KEYS = ("wacc", "terminal_growth", "revenue_growth", "ebit_margin",
                   "tax_rate", "erp", "beta", "ronic")
PERCENT_KEYS = set(ASSUMPTION_KEYS) - {"beta"}


class SetAssumption(_Intent):
    """Override one DCF assumption for a symbol."""

    intent: Literal["set_assumption"] = "set_assumption"
    symbol: Symbol
    key: Literal["wacc", "terminal_growth", "revenue_growth", "ebit_margin",
                 "tax_rate", "erp", "beta", "ronic"]
    value: Num = Field(description="as written by the user, e.g. '9%' or '1.1'")

    @model_validator(mode="before")
    @classmethod
    def _percent(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("key") in PERCENT_KEYS and "value" in data:
            data = {**data, "value": to_fraction(data["value"])}
        return data

    @model_validator(mode="after")
    def _range(self) -> "SetAssumption":
        if self.key == "beta" and not (Decimal("-1") < self.value < Decimal("5")):
            raise ValueError("бета вне разумного диапазона")
        if self.key in PERCENT_KEYS and not (Decimal("-0.5") < self.value < Decimal("1")):
            raise ValueError("значение вне диапазона −50%…100%")
        return self


class SetLimit(_Intent):
    """Set a risk limit."""

    intent: Literal["set_limit"] = "set_limit"
    type: Literal["position_weight", "sector_weight"]
    value: Fraction = Field(gt=0, le=1, description="as written, e.g. '25%'")
    hard: bool = False


class Report(_Intent):
    """Portfolio report."""

    intent: Literal["report"] = "report"
    period: Literal["day", "week", "all"] = "day"


class Unknown(_Intent):
    intent: Literal["unknown"] = "unknown"
    reason: str = ""


Intent = Annotated[
    Union[PlaceOrder, RecordTrade, ValueCompany, SetAssumption, SetLimit, Report, Unknown],
    Field(discriminator="intent"),
]

INTENT_MODELS: dict[str, type[_Intent]] = {
    m.model_fields["intent"].default: m
    for m in (PlaceOrder, RecordTrade, ValueCompany, SetAssumption, SetLimit, Report, Unknown)
}


class Clarify(BaseModel):
    """Parser understood the intent but a required field is missing."""

    model_config = ConfigDict(frozen=True)

    intent: str
    missing: list[str]
    question: str
    partial: dict[str, Any] = Field(default_factory=dict)
