"""Phase 4: intent parser. Golden phrases for rules + router logic with a mocked LLM.
No network: the OpenAI client is replaced by a fake object."""
from __future__ import annotations

import json
from datetime import date
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.core.parser import rules
from app.core.parser.llm import LLMParser, build_tools
from app.core.parser.router import ParserRouter, validate
from app.core.parser.schemas import (
    PlaceOrder,
    RecordTrade,
    Report,
    SetAssumption,
    SetLimit,
    Unknown,
    ValueCompany,
)

TODAY = date(2026, 11, 28)
ROUTER = ParserRouter("rules")

# (phrase, expected intent object). Percent values: "9%" -> 0.09, dates relative to TODAY.
GOLDEN = [
    # --- PlaceOrder, Russian
    ("купи 10 AAPL", PlaceOrder(side="buy", symbol="AAPL", qty=D("10"))),
    ("Купи 10 aapl", PlaceOrder(side="buy", symbol="AAPL", qty=D("10"))),
    ("продай 5 msft по 410", PlaceOrder(side="sell", symbol="MSFT", qty=D("5"),
                                        type="limit", limit_price=D("410"))),
    ("купи 10 AAPL лимит 180.5", PlaceOrder(side="buy", symbol="AAPL", qty=D("10"),
                                            type="limit", limit_price=D("180.5"))),
    ("купи AAPL на 1000$", PlaceOrder(side="buy", symbol="AAPL", notional=D("1000"))),
    ("купи на $250 NVDA", PlaceOrder(side="buy", symbol="NVDA", notional=D("250"))),
    ("продай 3 TSLA по рынку", PlaceOrder(side="sell", symbol="TSLA", qty=D("3"))),
    ("купи 0,5 SPY", PlaceOrder(side="buy", symbol="SPY", qty=D("0.5"))),
    ("купи AAPL 15 штук", PlaceOrder(side="buy", symbol="AAPL", qty=D("15"))),
    ("@TraderQAZBOT купи 2 AMZN", PlaceOrder(side="buy", symbol="AMZN", qty=D("2"))),
    ("купи 10 brk.b", PlaceOrder(side="buy", symbol="BRK.B", qty=D("10"))),
    # --- PlaceOrder, English
    ("buy $500 of SPY", PlaceOrder(side="buy", symbol="SPY", notional=D("500"))),
    ("buy 10 shares of AAPL", PlaceOrder(side="buy", symbol="AAPL", qty=D("10"))),
    ("sell 3 TSLA at market", PlaceOrder(side="sell", symbol="TSLA", qty=D("3"))),
    ("sell 2 MSFT at 415.25", PlaceOrder(side="sell", symbol="MSFT", qty=D("2"),
                                         type="limit", limit_price=D("415.25"))),
    ("Buy 1 NVDA @ 120", PlaceOrder(side="buy", symbol="NVDA", qty=D("1"),
                                    type="limit", limit_price=D("120"))),
    ("buy 0.25 AAPL", PlaceOrder(side="buy", symbol="AAPL", qty=D("0.25"))),
    # --- RecordTrade
    ("купил вчера 20 NVDA по 120 комиссия 1",
     RecordTrade(side="buy", symbol="NVDA", qty=D("20"), price=D("120"), fees=D("1"),
                 date=date(2026, 11, 27))),
    ("продал 5 AAPL по 190", RecordTrade(side="sell", symbol="AAPL", qty=D("5"),
                                         price=D("190"))),
    ("купила 3 MSFT по 400,50 сегодня", RecordTrade(side="buy", symbol="MSFT", qty=D("3"),
                                                    price=D("400.50"), date=TODAY)),
    ("купил 10 SPY по 450 25.11.2026", RecordTrade(side="buy", symbol="SPY", qty=D("10"),
                                                   price=D("450"), date=date(2026, 11, 25))),
    ("bought 10 AAPL at 180 fee 0.5 yesterday",
     RecordTrade(side="buy", symbol="AAPL", qty=D("10"), price=D("180"), fees=D("0.5"),
                 date=date(2026, 11, 27))),
    ("sold 2 MSFT at 420 on 27.11", RecordTrade(side="sell", symbol="MSFT", qty=D("2"),
                                                price=D("420"), date=date(2026, 11, 27))),
    # --- ValueCompany
    ("оцени MSFT", ValueCompany(symbol="MSFT")),
    ("оценка nvda", ValueCompany(symbol="NVDA")),
    ("value AAPL", ValueCompany(symbol="AAPL")),
    ("DCF for MSFT", ValueCompany(symbol="MSFT")),
    # --- SetAssumption
    ("MSFT wacc 9%", SetAssumption(symbol="MSFT", key="wacc", value=D("0.09"))),
    ("wacc для MSFT 8.5%", SetAssumption(symbol="MSFT", key="wacc", value=D("0.085"))),
    ("MSFT g 2.5%", SetAssumption(symbol="MSFT", key="terminal_growth", value=D("0.025"))),
    ("рост выручки AAPL 12%", SetAssumption(symbol="AAPL", key="revenue_growth",
                                            value=D("0.12"))),
    ("бета NVDA 1.3", SetAssumption(symbol="NVDA", key="beta", value=D("1.3"))),
    ("set wacc AAPL to 10", SetAssumption(symbol="AAPL", key="wacc", value=D("0.10"))),
    ("налог MSFT 21%", SetAssumption(symbol="MSFT", key="tax_rate", value=D("0.21"))),
    # --- SetLimit
    ("лимит на бумагу 25%", SetLimit(type="position_weight", value=D("0.25"))),
    ("жёсткий лимит на бумагу 35%", SetLimit(type="position_weight", value=D("0.35"),
                                             hard=True)),
    ("лимит на сектор 50%", SetLimit(type="sector_weight", value=D("0.5"))),
    ("position limit 20% hard", SetLimit(type="position_weight", value=D("0.2"), hard=True)),
    # --- Report
    ("отчёт", Report(period="day")),
    ("отчет за неделю", Report(period="week")),
    ("покажи отчёт за всё время", Report(period="all")),
    ("report week", Report(period="week")),
]


@pytest.mark.parametrize("text,expected", GOLDEN, ids=[g[0] for g in GOLDEN])
def test_golden_rules(text, expected):
    res = ROUTER.parse(text, today=TODAY)
    assert res.clarify is None, res.clarify
    assert res.source == "rules"
    assert res.intent == expected


def test_golden_set_is_big_enough_and_rules_coverage():
    assert len(GOLDEN) >= 30
    parsed = sum(ROUTER.parse(t, today=TODAY).intent == e for t, e in GOLDEN)
    assert parsed / len(GOLDEN) >= 0.9


# --- clarifying questions -----------------------------------------------------

@pytest.mark.parametrize("text,intent,missing,word", [
    ("купи AAPL", "place_order", ["qty"], "Сколько AAPL купить"),
    ("продай TSLA", "place_order", ["qty"], "продать"),
    ("купи 10", "place_order", ["symbol"], "тикер"),
    ("купил 20 NVDA", "record_trade", ["price"], "По какой цене"),
    ("оцени", "value_company", ["symbol"], "тикер"),
    ("wacc 9%", "set_assumption", ["symbol"], "тикер"),
    ("лимит 25%", "set_limit", ["type"], "на сектор"),
    ("лимит на бумагу", "set_limit", ["value"], "25%"),
])
def test_missing_field_asks_question(text, intent, missing, word):
    res = ROUTER.parse(text, today=TODAY)
    assert res.intent is None
    assert res.clarify.intent == intent
    assert res.clarify.missing == missing
    assert word in res.clarify.question


def test_clarify_keeps_partial_fields():
    res = ROUTER.parse("купи AAPL", today=TODAY)
    assert res.clarify.partial == {"side": "buy", "symbol": "AAPL"}
    # the bot can merge the answer and validate again
    res2 = validate({"intent": "place_order", **res.clarify.partial, "qty": "10"}, today=TODAY)
    assert res2.intent == PlaceOrder(side="buy", symbol="AAPL", qty=D("10"))


# --- refusals / unknown -------------------------------------------------------

@pytest.mark.parametrize("text", [
    "привет, как дела?",
    "",
    "/ping",
    "что думаешь о рынке",
])
def test_unknown(text):
    res = ROUTER.parse(text, today=TODAY)
    assert isinstance(res.intent, Unknown)
    assert not res.ok


@pytest.mark.parametrize("text", [
    "купи -5 AAPL",            # negative qty must not silently become a buy of 5
    "купил 10 AAPL по 100 01.12.2026",  # future date
    "лимит на бумагу 150%",    # > 100%
    "купи 10 AAPL на $500",    # both qty and notional
])
def test_invalid_values_are_refused_not_guessed(text):
    res = ROUTER.parse(text, today=TODAY)
    if res.intent is not None and not isinstance(res.intent, Unknown):
        pytest.fail(f"should not produce an actionable intent: {res.intent}")


def test_rules_parse_returns_raw_strings_only():
    raw = rules.parse("MSFT wacc 9%")
    assert raw == {"intent": "set_assumption", "key": "wacc", "value": "9%", "symbol": "MSFT"}


# --- LLM layer (mocked) -------------------------------------------------------

class FakeCompletions:
    def __init__(self, tool_name=None, args=None, exc=None):
        self.tool_name, self.args, self.exc = tool_name, args, exc
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        calls = None
        if self.tool_name:
            fn = SimpleNamespace(name=self.tool_name, arguments=json.dumps(self.args))
            calls = [SimpleNamespace(function=fn)]
        msg = SimpleNamespace(tool_calls=calls, content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def fake_llm(**kw) -> tuple[LLMParser, FakeCompletions]:
    comp = FakeCompletions(**kw)
    client = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    return LLMParser("http://fake", "k", "fake-model", client=client), comp


def test_tools_schema_is_valid_json_without_intent():
    tools = build_tools()
    assert {t["function"]["name"] for t in tools} == {
        "place_order", "record_trade", "value_company", "set_assumption", "set_limit", "report"}
    for t in tools:
        params = t["function"]["parameters"]
        assert "intent" not in params["properties"]
        json.dumps(t)


def test_rules_mode_never_calls_llm():
    llm, comp = fake_llm(tool_name="place_order", args={"side": "buy", "symbol": "AAPL",
                                                        "qty": "1"})
    router = ParserRouter("rules", llm)
    res = router.parse("хочу немного яблок", today=TODAY)
    assert isinstance(res.intent, Unknown)
    assert comp.calls == []


def test_hybrid_uses_rules_first():
    llm, comp = fake_llm(tool_name="report", args={})
    res = ParserRouter("hybrid", llm).parse("купи 10 AAPL", today=TODAY)
    assert res.source == "rules" and isinstance(res.intent, PlaceOrder)
    assert comp.calls == []


def test_hybrid_falls_back_to_llm_and_validates():
    llm, comp = fake_llm(tool_name="place_order",
                         args={"side": "buy", "symbol": "aapl", "qty": 3})
    res = ParserRouter("hybrid", llm).parse("закинь пару-тройку яблок", today=TODAY)
    assert res.source == "llm"
    assert res.intent == PlaceOrder(side="buy", symbol="AAPL", qty=D("3"))
    call = comp.calls[0]
    assert call["timeout"] == 10.0 and call["tools"] and call["model"] == "fake-model"


def test_llm_output_still_goes_through_validation():
    # LLM "invents" a negative qty -> rejected by pydantic, not executed
    llm, _ = fake_llm(tool_name="place_order", args={"side": "buy", "symbol": "AAPL", "qty": -3})
    res = ParserRouter("hybrid", llm).parse("что-то странное", today=TODAY)
    assert isinstance(res.intent, Unknown) and res.source == "llm"


def test_llm_missing_field_becomes_question():
    llm, _ = fake_llm(tool_name="record_trade", args={"side": "buy", "symbol": "NVDA", "qty": "5"})
    res = ParserRouter("hybrid", llm).parse("взял пять нвидий", today=TODAY)
    assert res.clarify and res.clarify.missing == ["price"]


@pytest.mark.parametrize("kw", [
    dict(exc=TimeoutError("timeout")),
    dict(exc=RuntimeError("500")),
    dict(tool_name=None),                    # model answered with text, no tool call
    dict(tool_name="drop_database", args={}),  # hallucinated tool
])
def test_llm_failures_return_none_and_bot_still_answers(kw):
    llm, _ = fake_llm(**kw)
    assert llm.parse("что угодно") is None
    res = ParserRouter("hybrid", llm).parse("что угодно", today=TODAY)
    assert isinstance(res.intent, Unknown)


def test_llm_bad_json_returns_none():
    llm, comp = fake_llm(tool_name="report", args={})
    comp.args = None
    comp.create_orig = comp.create

    def bad(**kwargs):
        r = comp.create_orig(**kwargs)
        r.choices[0].message.tool_calls[0].function.arguments = "{not json"
        return r

    comp.create = bad
    assert llm.parse("отчёт пожалуйста") is None


def test_router_from_settings_without_llm_config():
    s = Settings(_env_file=None, parser_mode="hybrid")  # no LLM_BASE_URL / LLM_MODEL
    router = ParserRouter.from_settings(s)
    assert router.llm is None
    assert isinstance(router.parse("купи 1 AAPL", today=TODAY).intent, PlaceOrder)
    assert ParserRouter.from_settings(Settings(_env_file=None)).mode == "rules"
