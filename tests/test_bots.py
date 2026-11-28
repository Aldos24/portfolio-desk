"""Phase 2: event bus, speaker, routing filters, audit. No network: a fake aiogram session
records every Bot API call instead of sending it."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from itertools import count

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from aiogram.methods import DeleteMessage, GetMe, SendMessage
from aiogram.types import BotFullInfo, Chat, Message, MessageEntity, Update, User
from sqlalchemy import select

from app.bots.dispatcher import build_dispatcher
from app.core import events
from app.core.events import EventBus
from app.core.roles import Role
from app.core.speaker import Speaker
from app.db.models import AuditLog, init_db, make_session_factory
from decimal import Decimal

from app.services.reconciliation import ReconciliationService
from app.services.reports import ReportService
from app.services.risk import RiskService
from app.services.trading import TradingService
from tests.fakes import FakeBroker

GROUP_ID = -1001234567890
OTHER_GROUP_ID = -1009999999999
USER = User(id=555, is_bot=False, first_name="Aldiyar", username="aldiyar")

# Fake tokens: "<bot_id>:<secret>" — aiogram reads the bot id from the token.
TOKENS = {
    Role.TRADER: "1000001:" + "A" * 35,
    Role.RISK: "1000002:" + "B" * 35,
    Role.ANALYST: "1000003:" + "C" * 35,
    Role.REPORTER: "1000004:" + "D" * 35,
}
USERNAMES = {
    Role.TRADER: "TraderTestBot",
    Role.RISK: "RiskTestBot",
    Role.ANALYST: "AnalystTestBot",
    Role.REPORTER: "ReporterTestBot",
}


class FakeSession(BaseSession):
    """Records sent messages into a shared list; answers getMe."""

    def __init__(self, username: str, sent: list, fail_send: bool = False,
                 forbid_private: bool = False):
        super().__init__()
        self.username = username
        self.sent = sent
        self.fail_send = fail_send
        self.forbid_private = forbid_private  # user never pressed Start on this bot
        self.deleted: list = []
        self._ids = count(1000)

    async def make_request(self, bot, method, timeout=None):
        if isinstance(method, GetMe):
            return BotFullInfo.model_construct(
                id=bot.id, is_bot=True, first_name=self.username, username=self.username
            )
        if isinstance(method, SendMessage):
            if self.fail_send:
                raise TelegramBadRequest(method=method, message="chat not found")
            if self.forbid_private and method.chat_id > 0:
                raise TelegramForbiddenError(
                    method=method, message="Forbidden: bot can't initiate conversation with a user")
            self.sent.append((self.username, method.chat_id, method.text))
            return Message(message_id=next(self._ids), date=datetime.now(timezone.utc),
                           chat=Chat(id=method.chat_id, type="supergroup"), text=method.text)
        if isinstance(method, DeleteMessage):
            self.deleted.append((method.chat_id, method.message_id))
            return True
        raise AssertionError(f"unexpected API call {type(method).__name__}")

    async def close(self):
        pass

    async def stream_content(self, *a, **kw):  # pragma: no cover
        yield b""


@pytest.fixture
def env():
    sent: list = []
    speaker = Speaker()
    bus = EventBus()
    bots = {r: Bot(TOKENS[r], session=FakeSession(USERNAMES[r], sent,
                                                  forbid_private=r != Role.TRADER))
            for r in Role}
    for r, b in bots.items():
        speaker.register(r, b)
    asyncio.run(speaker.load_identities())
    engine = init_db("sqlite://")
    sf = make_session_factory(engine)
    broker = FakeBroker()
    trading = TradingService(sf, lambda tg_id: broker, bus)
    risk_svc = RiskService(sf)
    dp = build_dispatcher(allowed_chat_id=GROUP_ID, session_factory=sf, bus=bus, speaker=speaker,
                          trading=trading, risk_service=risk_svc,
                          report_service=ReportService(sf, risk_svc,
                                                       lambda: (Decimal("0.043"), "RF_FALLBACK")),
                          recon_service=ReconciliationService(sf))

    _ids = count(1)

    def feed(role: Role, text: str, chat_id: int = GROUP_ID, chat_type: str = "supergroup",
             reply_to_role: Role | None = None):
        entities = []
        if text.startswith("/"):
            cmd = text.split()[0]
            entities.append(MessageEntity(type="bot_command", offset=0, length=len(cmd)))
        for word in text.split():
            if word.startswith("@"):
                entities.append(MessageEntity(type="mention", offset=text.index(word),
                                               length=len(word)))
        reply = None
        if reply_to_role:
            b = bots[reply_to_role]
            reply = Message(message_id=1, date=datetime.now(timezone.utc),
                            chat=Chat(id=chat_id, type=chat_type),
                            from_user=User(id=b.id, is_bot=True, first_name="bot"), text="x")
        msg = Message(
            message_id=next(_ids), date=datetime.now(timezone.utc),
            chat=Chat(id=chat_id, type=chat_type), from_user=USER, text=text,
            entities=entities or None, reply_to_message=reply,
        )
        update = Update(update_id=next(_ids), message=msg)
        asyncio.run(dp.feed_update(bots[role], update))

    def by(username_role: Role):
        return [t for (u, _, t) in sent if u == USERNAMES[username_role]]

    yield dict(feed=feed, sent=sent, by=by, sf=sf, speaker=speaker, bus=bus, bots=bots)
    engine.dispose()


def private(env_feed, role, text):
    env_feed(role, text, chat_id=USER.id, chat_type="private")


# --- event bus ---------------------------------------------------------------

def test_bus_publish_runs_all_subscribers_and_isolates_failures():
    bus = EventBus()
    got = []

    async def a(p):
        got.append(("a", p["x"]))
        p["x"] = "mutated"  # must not affect other handlers

    async def boom(p):
        raise RuntimeError("subscriber bug")

    async def b(p):
        got.append(("b", p["x"]))

    bus.subscribe("e", a)
    bus.subscribe("e", a)  # duplicate ignored
    bus.subscribe("e", boom)
    bus.subscribe("e", b)
    n = asyncio.run(bus.publish("e", {"x": 1}))
    assert n == 3
    assert sorted(got) == [("a", 1), ("b", 1)]
    assert asyncio.run(bus.publish("nobody")) == 0

    bus.unsubscribe("e", boom)
    assert len(bus.subscribers("e")) == 2


def test_bus_rejects_sync_handler():
    with pytest.raises(TypeError):
        EventBus().subscribe("e", lambda p: None)


# --- speaker -----------------------------------------------------------------

def test_say_sends_from_the_right_bot(env):
    asyncio.run(env["speaker"].say(Role.RISK, GROUP_ID, "hello"))
    assert env["sent"] == [(USERNAMES[Role.RISK], GROUP_ID, "hello")]


def test_say_swallows_telegram_errors():
    sp = Speaker()
    sp.register(Role.RISK, Bot(TOKENS[Role.RISK], session=FakeSession("r", [], fail_send=True)))
    assert asyncio.run(sp.say(Role.RISK, 1, "x")) is None
    assert asyncio.run(sp.say(Role.ANALYST, 1, "x")) is None  # unregistered role


# --- /ping -------------------------------------------------------------------

def test_plain_ping_in_group_gets_roll_call_from_all_four(env):
    # Trader receives /ping and triggers PING_ALL; others answer via the bus
    env["feed"](Role.TRADER, "/ping")
    # Risk may also receive the plain /ping (privacy mode) — must not answer twice
    env["feed"](Role.RISK, "/ping")
    senders = [u for (u, _, _) in env["sent"]]
    assert sorted(senders) == sorted(USERNAMES.values())
    assert all("pong" in t for (_, _, t) in env["sent"])


def test_ping_addressed_to_one_bot(env):
    env["feed"](Role.RISK, f"/ping@{USERNAMES[Role.RISK]}")
    env["feed"](Role.TRADER, f"/ping@{USERNAMES[Role.RISK]}")  # Trader sees it too, ignores
    assert env["sent"] == [(USERNAMES[Role.RISK], GROUP_ID,
                            "🏓 pong — Риск-менеджер (risk) на связи")]


def test_ping_in_private(env):
    env["bots"][Role.ANALYST].session.forbid_private = False
    private(env["feed"], Role.ANALYST, "/ping")
    assert env["by"](Role.ANALYST) == ["🏓 pong — Аналитик (analyst) на связи"]


# --- chat filter -------------------------------------------------------------

def test_foreign_group_is_ignored_but_audited(env):
    env["feed"](Role.TRADER, "/ping", chat_id=OTHER_GROUP_ID)
    env["feed"](Role.TRADER, "купи 10 AAPL", chat_id=OTHER_GROUP_ID)
    assert env["sent"] == []
    with env["sf"]() as s:
        rows = s.scalars(select(AuditLog)).all()
    assert len(rows) == 2
    assert json.loads(rows[0].payload_json)["allowed"] is False


# --- /help, text, mentions ---------------------------------------------------

def test_help_lists_commands_of_all_bots(env):
    env["feed"](Role.TRADER, "/help")
    (text,) = env["by"](Role.TRADER)
    for word in ("/ping", "/help", "/demo_event", "Риск-менеджер", "Аналитик", "Репортёр"):
        assert word in text


def test_trader_accepts_plain_text_in_group(env):
    env["feed"](Role.TRADER, "купи 10 AAPL")
    assert len(env["by"](Role.TRADER)) == 1


def test_trader_ignores_text_for_other_bots(env):
    env["feed"](Role.TRADER, f"@{USERNAMES[Role.RISK]} что по рискам?")
    assert env["by"](Role.TRADER) == []


def test_role_bots_answer_only_when_mentioned(env):
    # Privacy-mode bots ignore group text themselves (no double answers) ...
    env["feed"](Role.RISK, f"@{USERNAMES[Role.RISK]} что по рискам?")
    env["feed"](Role.RISK, "просто болтаю")
    assert env["sent"] == []
    # ... Trader sees everything and relays text addressed to them
    env["feed"](Role.TRADER, "просто болтаю")                       # nobody addressed
    assert env["sent"] == []
    env["feed"](Role.TRADER, f"@{USERNAMES[Role.ANALYST]} привет")
    env["feed"](Role.TRADER, "ответ репортёру", reply_to_role=Role.REPORTER)
    assert len(env["by"](Role.ANALYST)) == 1
    assert len(env["by"](Role.REPORTER)) == 1
    assert env["by"](Role.RISK) == [] and env["by"](Role.TRADER) == []


def test_mention_in_private_with_trader_is_not_relayed(env):
    private(env["feed"], Role.TRADER, f"@{USERNAMES[Role.ANALYST]} привет")
    assert env["sent"] == []


def test_role_bot_answers_any_text_in_private(env):
    # user wrote to Reporter first, so Reporter may reply directly
    env["bots"][Role.REPORTER].session.forbid_private = False
    private(env["feed"], Role.REPORTER, "привет")
    assert len(env["by"](Role.REPORTER)) == 1


def test_demo_event_in_private_relays_via_trader(env):
    # Risk/Reporter can't write first to the user -> Trader delivers their messages
    private(env["feed"], Role.TRADER, "/demo_event")
    assert env["by"](Role.RISK) == [] and env["by"](Role.REPORTER) == []
    trader_msgs = env["by"](Role.TRADER)
    assert len(trader_msgs) == 3
    relayed = [t for t in trader_msgs if t.startswith("[")]
    assert {t.splitlines()[0] for t in relayed} == {"[Риск-менеджер]", "[Репортёр]"}
    assert all(f"@{USERNAMES[Role.RISK]}" in t or f"@{USERNAMES[Role.REPORTER]}" in t
               for t in relayed)


# --- /demo_event -------------------------------------------------------------

def test_demo_event_triggers_risk_and_reporter(env):
    env["feed"](Role.TRADER, "/demo_event")
    assert len(env["by"](Role.TRADER)) == 1
    (risk_msg,) = env["by"](Role.RISK)
    (rep_msg,) = env["by"](Role.REPORTER)
    assert "demo_event" in risk_msg and "Aldiyar" in risk_msg
    assert "demo_event" in rep_msg
    assert env["by"](Role.ANALYST) == []
    assert all(chat == GROUP_ID for (_, chat, _) in env["sent"])


def test_demo_event_survives_failing_subscriber(env):
    async def broken(p):
        raise RuntimeError("bug")

    env["bus"].subscribe(events.DEMO_EVENT, broken)
    env["feed"](Role.TRADER, "/demo_event")
    assert len(env["by"](Role.RISK)) == 1 and len(env["by"](Role.REPORTER)) == 1


# --- audit -------------------------------------------------------------------

def test_every_incoming_message_is_audited(env):
    env["feed"](Role.TRADER, "/ping")
    env["feed"](Role.RISK, "не мне")  # ignored by handlers, still audited
    private(env["feed"], Role.TRADER, "привет")
    with env["sf"]() as s:
        rows = s.scalars(select(AuditLog).order_by(AuditLog.id)).all()
    assert [r.event for r in rows] == ["message_in"] * 3
    assert all(r.tg_id == USER.id for r in rows)
    payloads = [json.loads(r.payload_json) for r in rows]
    assert [p["role"] for p in payloads] == ["trader", "risk", "trader"]
    assert payloads[0]["text"] == "/ping"
    assert payloads[2]["chat_type"] == "private"


# --- Trader text -> parser (Phase 4 wiring) -----------------------------------

def test_trader_parses_order_phrase(env):
    env["feed"](Role.TRADER, "купи 10 AAPL")
    (text,) = env["by"](Role.TRADER)
    assert text.startswith("🧾 Заявка: 🟢 Покупка: 10 AAPL, рыночный ордер")


def test_trader_parses_assumption_and_limit(env):
    env["feed"](Role.TRADER, "MSFT wacc 9%")
    env["feed"](Role.TRADER, "жёсткий лимит на бумагу 35%")
    a = env["by"](Role.ANALYST)    # assumptions are answered by Analyst
    assert a[0] == "⏳ MSFT: WACC → 9.00%, пересчитываю…"
    assert env["by"](Role.TRADER) == []
    (b,) = env["by"](Role.RISK)   # limits are answered by Risk
    assert b == "🛡 Лимит обновлён: вес одной бумаги: 35.0% (жёсткий)"


def test_unknown_text_silent_in_group_hint_in_private(env):
    env["feed"](Role.TRADER, "всем привет, как выходные?")
    assert env["by"](Role.TRADER) == []
    private(env["feed"], Role.TRADER, "всем привет")
    (text,) = env["by"](Role.TRADER)
    assert "купи 10 AAPL" in text  # examples


def test_invalid_values_explained_in_group(env):
    env["feed"](Role.TRADER, "лимит на бумагу 150%")
    (text,) = env["by"](Role.TRADER)
    assert text.startswith("⚠️ Некорректные данные")


def test_clarify_flow_with_bare_number(env):
    env["feed"](Role.TRADER, "купи AAPL")
    env["feed"](Role.TRADER, "10")
    q, done = env["by"](Role.TRADER)
    assert q.startswith("❓ Сколько AAPL купить")
    assert done.startswith("🧾 Заявка: 🟢 Покупка: 10 AAPL")


def test_clarify_flow_dollar_answer_becomes_notional(env):
    private(env["feed"], Role.TRADER, "купи SPY")
    private(env["feed"], Role.TRADER, "$500")
    _, done = env["by"](Role.TRADER)
    assert "SPY на $500" in done


def test_clarify_flow_with_phrase_and_cancel(env):
    env["feed"](Role.TRADER, "купил 20 NVDA")
    env["feed"](Role.TRADER, "по 120 вчера")
    q, done = env["by"](Role.TRADER)
    assert "По какой цене" in q
    assert "20 NVDA по $120" in done

    env["feed"](Role.TRADER, "продай TSLA")
    env["feed"](Role.TRADER, "/cancel")
    env["feed"](Role.TRADER, "5")  # after cancel a bare number is just chatter -> silent
    assert env["by"](Role.TRADER)[2:] == ["❓ Сколько TSLA продать? Укажи количество акций "
                                         "или сумму в $, например «10 TSLA» или «на $500».\n"
                                         "/cancel — отменить", "Ок, отменил."]


def test_trader_uses_llm_only_in_hybrid(env):
    calls = []

    class FakeLLM:
        def parse(self, text):
            calls.append(text)
            return {"intent": "value_company", "symbol": "msft"}

    from app.bots.dispatcher import build_dispatcher
    from app.core.parser.router import ParserRouter

    dp = build_dispatcher(allowed_chat_id=GROUP_ID, session_factory=env["sf"],
                          bus=EventBus(), speaker=env["speaker"],
                          parser=ParserRouter("hybrid", FakeLLM()))
    msg = Message(message_id=999, date=datetime.now(timezone.utc),
                  chat=Chat(id=USER.id, type="private"), from_user=USER,
                  text="что там у майкрософта по стоимости")
    asyncio.run(dp.feed_update(env["bots"][Role.TRADER], Update(update_id=999, message=msg)))
    assert calls == ["что там у майкрософта по стоимости"]
    # Analyst can't write first in private -> relayed through Trader
    assert any("Считаю DCF для MSFT" in t for t in env["by"](Role.TRADER))
