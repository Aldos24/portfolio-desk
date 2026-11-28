"""Phase 5: order flow on mocks (fake Alpaca broker + fake Telegram session). No network.

Covers: successful fill, partial fill, reject (sync + async), confirmation timeout,
double press, foreign user press, cancel, closed market, pre-trade refusals,
RecordTrade, idempotent fills, paper-only stream guard.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from decimal import Decimal as D
from itertools import count
from types import SimpleNamespace

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import AnswerCallbackQuery, EditMessageText, GetMe, SendMessage
from aiogram.types import BotFullInfo, CallbackQuery, Chat, Message, Update, User
from sqlalchemy import select

from app.adapters.alpaca_client import (
    LiveTradingForbidden,
    TradeUpdateInfo,
    convert_trade_update,
    make_trade_stream,
)
from app.bots.dispatcher import build_dispatcher
from app.core import events
from app.core.events import EventBus
from app.core.roles import Role
from app.core.speaker import Speaker
from app.db.models import Order, Position, Trade, init_db, make_session_factory
from app.services.accounts import NotConnected
from app.services.streams import TradeStreamManager
from app.services.trading import TradingService
from tests.fakes import FakeBroker

GROUP = -1001234567890
ALICE = User(id=555, is_bot=False, first_name="Alice", username="alice")
BOB = User(id=777, is_bot=False, first_name="Bob", username="bob")
TOKEN = "1000001:" + "A" * 35


class RecordingSession(BaseSession):
    def __init__(self):
        super().__init__()
        self.sent: list[SendMessage] = []
        self.edits: list[EditMessageText] = []
        self.answers: list[AnswerCallbackQuery] = []
        self._ids = count(100)

    async def make_request(self, bot, method, timeout=None):
        if isinstance(method, GetMe):
            return BotFullInfo.model_construct(id=bot.id, is_bot=True, first_name="T",
                                               username="TraderTestBot")
        if isinstance(method, SendMessage):
            self.sent.append(method)
            return Message(message_id=next(self._ids), date=datetime.now(timezone.utc),
                           chat=Chat(id=method.chat_id, type="supergroup"), text=method.text)
        if isinstance(method, EditMessageText):
            self.edits.append(method)
            return True
        if isinstance(method, AnswerCallbackQuery):
            self.answers.append(method)
            return True
        raise AssertionError(f"unexpected call {type(method).__name__}")

    async def close(self):
        pass

    async def stream_content(self, *a, **kw):  # pragma: no cover
        yield b""


class Harness:
    def __init__(self, broker: FakeBroker | None = None, timeout: float = 60,
                 provider=None, risk_service=None):
        self.broker = broker or FakeBroker()
        self.session = RecordingSession()
        self.bot = Bot(TOKEN, session=self.session)
        self.speaker = Speaker()
        self.speaker.register(Role.TRADER, self.bot)
        self.bus = EventBus()
        self.engine = init_db("sqlite://")
        self.sf = make_session_factory(self.engine)
        if risk_service == "auto":
            from app.services.risk import RiskService
            risk_service = RiskService(self.sf, lambda tg: self.broker,
                                       lambda sym: "Технологии")
        self.risk_service = risk_service
        self.trading = TradingService(self.sf, provider or (lambda tg: self.broker), self.bus,
                                      risk_service=risk_service)
        self.published: list[tuple[str, dict]] = []
        for name in (events.ORDER_FILLED, events.ORDER_UPDATE):
            async def rec(p, _n=name):
                self.published.append((_n, p))
            self.bus.subscribe(name, rec)
        self.dp = build_dispatcher(allowed_chat_id=GROUP, session_factory=self.sf, bus=self.bus,
                                   speaker=self.speaker, trading=self.trading,
                                   confirm_timeout=timeout, risk_service=risk_service)
        self._ids = count(1)

    async def say(self, text: str, user: User = ALICE) -> None:
        msg = Message(message_id=next(self._ids), date=datetime.now(timezone.utc),
                      chat=Chat(id=GROUP, type="supergroup"), from_user=user, text=text)
        await self.dp.feed_update(self.bot, Update(update_id=next(self._ids), message=msg))

    def last_keyboard(self):
        for m in reversed(self.session.sent):
            if m.reply_markup is not None:
                return m.reply_markup
        return None

    def button(self, kind: str) -> str:
        row = self.last_keyboard().inline_keyboard[0]
        return (row[0] if kind == "ok" else row[1]).callback_data

    async def press(self, data: str, user: User = ALICE) -> None:
        conf = Message(message_id=100, date=datetime.now(timezone.utc),
                       chat=Chat(id=GROUP, type="supergroup"), text="conf")
        cb = CallbackQuery(id=str(next(self._ids)), from_user=user, chat_instance="ci",
                           data=data, message=conf)
        await self.dp.feed_update(self.bot, Update(update_id=next(self._ids), callback_query=cb))

    def texts(self) -> list[str]:
        return [m.text for m in self.session.sent]

    def edits(self) -> list[str]:
        return [e.text for e in self.session.edits]

    def alerts(self) -> list[str]:
        return [a.text for a in self.session.answers if a.text]

    def orders(self) -> list[Order]:
        with self.sf() as s:
            return list(s.scalars(select(Order)))

    def trades(self) -> list[Trade]:
        with self.sf() as s:
            return list(s.scalars(select(Trade).order_by(Trade.id)))

    def position(self, symbol: str) -> Position | None:
        with self.sf() as s:
            return s.get(Position, (ALICE.id, symbol))


def run(coro):
    return asyncio.run(coro)


def fill(coid, event, exec_qty, price, filled, order_qty="10", symbol="AAPL", side="buy"):
    return TradeUpdateInfo(event=event, client_order_id=coid, symbol=symbol, side=side,
                           exec_qty=D(exec_qty) if exec_qty else None,
                           exec_price=D(price) if price else None,
                           filled_qty=D(filled), order_qty=D(order_qty) if order_qty else None,
                           timestamp=datetime(2026, 11, 28, 15, 0, tzinfo=timezone.utc))


# --- happy path -------------------------------------------------------------------

def test_success_flow_and_fill():
    async def scenario():
        h = Harness()
        await h.say("купи 10 AAPL")
        conf = h.texts()[-1]
        assert conf.startswith("🧾 Заявка: 🟢 Покупка: 10 AAPL, рыночный ордер")
        # est cost = 10 * ask 190.10 = 1901.00
        assert "Оценка суммы: ~$1,901.00" in conf and "Рынок: открыт" in conf
        assert "🛡 Риск-проверка: ок" in conf
        assert h.last_keyboard().inline_keyboard[0][0].text == "✅ Отправить"

        await h.press(h.button("ok"))
        assert len(h.broker.submitted) == 1
        spec = h.broker.submitted[0]
        (order,) = h.orders()
        assert order.status == "submitted" and order.client_order_id == spec.client_order_id
        assert len(spec.client_order_id) == 36  # UUID
        assert json.loads(order.parsed_json)["chat_id"] == GROUP
        assert h.edits()[-1].startswith("📨 Ордер отправлен в Alpaca")

        # stream: full fill 10 @ 190.05
        await h.trading.handle_trade_update(ALICE.id, fill(spec.client_order_id, "fill",
                                                           "10", "190.05", "10"))
        (t,) = h.trades()
        assert (t.qty, t.price, t.source, t.order_id) == (D("10"), D("190.05"), "alpaca", order.id)
        pos = h.position("AAPL")
        assert (pos.qty, pos.avg_cost) == (D("10"), D("190.05"))
        assert h.orders()[0].status == "filled"
        name, payload = h.published[-1]
        assert name == events.ORDER_FILLED and payload["partial"] is False
        assert h.texts()[-1].startswith("✅ Ордер исполнен: Куплено 10 AAPL по $190.05")
        h.engine.dispose()
    run(scenario())


def test_partial_fill_then_fill_and_redelivery_is_idempotent():
    async def scenario():
        h = Harness()
        await h.say("купи 10 AAPL")
        await h.press(h.button("ok"))
        coid = h.broker.submitted[0].client_order_id

        await h.trading.handle_trade_update(ALICE.id, fill(coid, "partial_fill", "4", "190", "4"))
        assert h.orders()[0].status == "partially_filled"
        assert "🟡 Частичное исполнение: Куплено 4 AAPL по $190.00" in h.texts()[-1]
        assert "Исполнено 4 из 10" in h.texts()[-1]

        # same event delivered again -> nothing new
        await h.trading.handle_trade_update(ALICE.id, fill(coid, "partial_fill", "4", "190", "4"))
        assert len(h.trades()) == 1

        await h.trading.handle_trade_update(ALICE.id, fill(coid, "fill", "6", "190.5", "10"))
        assert [t.qty for t in h.trades()] == [D("4"), D("6")]
        # avg = (4*190 + 6*190.5)/10 = (760 + 1143)/10 = 190.3
        pos = h.position("AAPL")
        assert (pos.qty, pos.avg_cost) == (D("10"), D("190.3"))
        assert h.orders()[0].status == "filled"
        h.engine.dispose()
    run(scenario())


def test_sell_fill_reports_realized_pnl():
    async def scenario():
        h = Harness(FakeBroker(positions={"AAPL": "10"}))
        await h.say("купи 10 AAPL")
        await h.press(h.button("ok"))
        await h.trading.handle_trade_update(
            ALICE.id, fill(h.broker.submitted[0].client_order_id, "fill", "10", "100", "10"))
        await h.say("продай 4 AAPL")
        await h.press(h.button("ok"))
        await h.trading.handle_trade_update(
            ALICE.id, fill(h.broker.submitted[1].client_order_id, "fill", "4", "110", "4",
                           order_qty="4", side="sell"))
        # realized = (110 - 100) * 4 = 40
        assert "Реализованный P&L: $40.00" in h.texts()[-1]
        assert h.position("AAPL").qty == D("6")
        h.engine.dispose()
    run(scenario())


# --- rejects ----------------------------------------------------------------------

def test_reject_from_api_shows_reason():
    async def scenario():
        h = Harness(FakeBroker(reject="insufficient buying power"))
        await h.say("купи 10 AAPL")
        await h.press(h.button("ok"))
        assert h.edits()[-1].startswith("❌ Alpaca отклонила ордер: insufficient buying power")
        (order,) = h.orders()
        assert order.status == "rejected"
        assert json.loads(order.parsed_json)["reason"] == "insufficient buying power"
        assert h.trades() == []
        h.engine.dispose()
    run(scenario())


def test_async_reject_from_stream():
    async def scenario():
        h = Harness()
        await h.say("купи 10 AAPL")
        await h.press(h.button("ok"))
        coid = h.broker.submitted[0].client_order_id
        await h.trading.handle_trade_update(ALICE.id, fill(coid, "rejected", None, None, "0"))
        assert h.orders()[0].status == "rejected"
        assert h.texts()[-1] == "❌ Alpaca отклонила ордер AAPL."
        # repeated event -> no second message
        n = len(h.texts())
        await h.trading.handle_trade_update(ALICE.id, fill(coid, "rejected", None, None, "0"))
        assert len(h.texts()) == n
        h.engine.dispose()
    run(scenario())


# --- confirmation protections -----------------------------------------------------

def test_confirmation_timeout():
    async def scenario():
        h = Harness(timeout=0.05)
        await h.say("купи 10 AAPL")
        ok = h.button("ok")
        await asyncio.sleep(0.15)
        assert h.edits()[-1].startswith("⌛ Время на подтверждение вышло")
        await h.press(ok)
        assert h.broker.submitted == [] and h.orders() == []
        assert h.alerts()[-1] == "Время на подтверждение вышло."
        h.engine.dispose()
    run(scenario())


def test_double_press_sends_one_order():
    async def scenario():
        h = Harness()
        await h.say("купи 10 AAPL")
        ok = h.button("ok")
        await asyncio.gather(h.press(ok), h.press(ok))   # simultaneous taps
        await h.press(ok)                                # and a late one
        assert len(h.broker.submitted) == 1
        assert len(h.orders()) == 1
        assert sum("повторно не отправляю" in a or "Уже отправляю" in a for a in h.alerts()) == 2
        h.engine.dispose()
    run(scenario())


def test_only_author_can_confirm():
    async def scenario():
        h = Harness()
        await h.say("купи 10 AAPL")
        await h.press(h.button("ok"), user=BOB)
        assert h.broker.submitted == []
        assert "только автор" in h.alerts()[-1]
        await h.press(h.button("ok"))
        assert len(h.broker.submitted) == 1
        h.engine.dispose()
    run(scenario())


def test_cancel_button():
    async def scenario():
        h = Harness()
        await h.say("купи 10 AAPL")
        await h.press(h.button("no"))
        await h.press(h.button("ok"))
        assert h.broker.submitted == [] and h.orders() == []
        assert h.edits()[-1].startswith("❌ Отменено")
        assert h.alerts()[-1] == "Заявка уже отменена."
        h.engine.dispose()
    run(scenario())


def test_market_closed_offers_order_for_open():
    async def scenario():
        h = Harness(FakeBroker(is_open=False))
        await h.say("купи 10 AAPL")
        conf = h.texts()[-1]
        assert "Рынок: закрыт, откроется 30.11 19:30 (Алматы)" in conf
        assert "Поставить ордер на открытие рынка или отменить?" in conf
        assert h.last_keyboard().inline_keyboard[0][0].text == "✅ Поставить на открытие"
        h.engine.dispose()
    run(scenario())


# --- pre-trade refusals -----------------------------------------------------------

@pytest.mark.parametrize("broker,text,expected", [
    (FakeBroker(found=False), "купи 1 ZZZZ", "Тикер ZZZZ не найден"),
    (FakeBroker(tradable=False), "купи 1 AAPL", "недоступен для торговли"),
    (FakeBroker(fractionable=False), "купи 0.5 AAPL", "не поддерживает дробные"),
    # 100 * 190.10 = 19010 > 5000
    (FakeBroker(buying_power="5000"), "купи 100 AAPL", "нужно ~$19,010.00, доступно $5,000.00"),
    (FakeBroker(), "продай 5 AAPL", "нет позиции AAPL"),
    (FakeBroker(positions={"AAPL": "3"}), "продай 5 AAPL", "только 3 AAPL"),
])
def test_pretrade_refusals(broker, text, expected):
    async def scenario():
        h = Harness(broker)
        await h.say(text)
        msg = h.texts()[-1]
        assert "⛔ Ордер не отправлен" in msg and expected in msg
        assert h.last_keyboard() is None and h.orders() == []
        h.engine.dispose()
    run(scenario())


def test_not_connected_and_alpaca_down():
    async def scenario():
        def provider(tg):
            raise NotConnected("no keys")
        h = Harness(provider=provider)
        await h.say("купи 1 AAPL")
        assert h.texts()[-1].startswith("Сначала подключи paper-счёт")
        h.engine.dispose()

        h2 = Harness(FakeBroker(unavailable=True))
        await h2.say("купи 1 AAPL")
        assert h2.texts()[-1].startswith("❌ Alpaca сейчас недоступна")
        h2.engine.dispose()
    run(scenario())


# --- RecordTrade ------------------------------------------------------------------

def test_record_trade_manual():
    async def scenario():
        h = Harness(FakeBroker(bid="119", ask="121"))   # market ~120: price check passes
        await h.say("купил вчера 20 NVDA по 120 комиссия 1")
        (t,) = h.trades()
        assert (t.source, t.order_id, t.qty, t.price, t.fees) == ("manual", None, D("20"),
                                                                  D("120"), D("1"))
        from datetime import date, timedelta
        assert t.ts.date() == date.today() - timedelta(days=1)  # "вчера" stored as trade date
        # avg = (20*120 + 1)/20 = 2401/20 = 120.05
        pos = h.position("NVDA")
        assert pos.avg_cost == D("120.05")
        assert h.texts()[-1].startswith("📝 Записал внешнюю сделку")
        assert "средняя $120.05" in h.texts()[-1]
        name, payload = h.published[-1]
        assert name == events.ORDER_FILLED and payload["source"] == "manual"
        assert len(h.texts()) == 1   # Trader does not echo manual trades twice
        assert h.broker.submitted == []

        await h.say("продал 50 NVDA по 130")
        assert "шорты запрещены" in h.texts()[-1]
        assert len(h.trades()) == 1
        h.engine.dispose()
    run(scenario())


def test_unknown_order_update_is_ignored():
    async def scenario():
        h = Harness()
        await h.trading.handle_trade_update(ALICE.id, fill("not-ours", "fill", "1", "1", "1"))
        assert h.trades() == [] and h.published == []
        h.engine.dispose()
    run(scenario())


# --- stream adapter ---------------------------------------------------------------

def test_trade_stream_is_paper_only():
    with pytest.raises(LiveTradingForbidden):
        make_trade_stream("AK" + "X" * 18, "s" * 40)
    stream = make_trade_stream("PK" + "X" * 18, "s" * 40)
    assert "paper-api" in str(getattr(stream._endpoint, "value", stream._endpoint))


def test_convert_trade_update():
    order = SimpleNamespace(client_order_id="c1", symbol="AAPL",
                            side=SimpleNamespace(value="buy"), filled_qty="4", qty="10")
    u = SimpleNamespace(event=SimpleNamespace(value="partial_fill"), order=order,
                        qty=4.0, price=190.5, timestamp=None)
    info = convert_trade_update(u)
    assert (info.event, info.side, info.exec_qty, info.exec_price, info.filled_qty) == (
        "partial_fill", "buy", D("4.0"), D("190.5"), D("4"))


def test_stream_manager_routes_updates():
    async def scenario():
        got = []

        class FakeStream:
            def __init__(self):
                self.handler, self.stopped = None, False
                self.release = asyncio.Event()

            def subscribe_trade_updates(self, h):
                self.handler = h

            async def _run_forever(self):
                await self.release.wait()

            def stop(self):
                self.stopped = True
                self.release.set()

        streams = {}

        def factory(k, s):
            streams[k] = FakeStream()
            return streams[k]

        accounts = SimpleNamespace(connected_user_ids=lambda: [1, 2],
                                   get_credentials=lambda tg: (f"PK{tg}", "secret"))

        async def on_update(tg, info):
            got.append((tg, info.event))

        mgr = TradeStreamManager(accounts, on_update, factory)
        assert mgr.start_all() == 2
        await asyncio.sleep(0)
        order = SimpleNamespace(client_order_id="c", symbol="X", side="buy", filled_qty="1", qty="1")
        await streams["PK1"].handler(SimpleNamespace(event="fill", order=order, qty=1, price=1,
                                                     timestamp=None))
        assert got == [(1, "fill")] and mgr.is_running(1)
        mgr.stop(1)
        assert streams["PK1"].stopped and not mgr.is_running(1)
        mgr.stop_all()
    run(scenario())


# --- manual trades: price sanity check and /undo ------------------------------------

def action_button(h: Harness, kind: str) -> str:
    row = h.last_keyboard().inline_keyboard[0]
    return (row[0] if kind == "ok" else row[1]).callback_data


def test_manual_trade_far_from_market_asks_first():
    async def scenario():
        h = Harness()   # quote 189.90 / 190.10 -> mid 190
        await h.say("купил 10 AAPL по 100")
        # |100 - 190| / 190 = 47% > 20% -> confirmation, nothing recorded yet
        msg = h.texts()[-1]
        assert msg.startswith("⚠️ Цена $100.00 отличается от рынка ($190.00) на 47%")
        assert "в Alpaca ничего не отправляется" in msg
        assert h.trades() == []
        await h.press(action_button(h, "no"))
        assert h.texts()[-1] == "Не записываю." and h.trades() == []

        await h.say("купил 10 AAPL по 100")
        await h.press(action_button(h, "ok"))
        assert len(h.trades()) == 1
        assert h.texts()[-1].startswith("📝 Записал внешнюю сделку (в Alpaca не отправлялась)")
        await h.press(action_button(h, "ok"))          # double press -> no second trade
        assert len(h.trades()) == 1 and h.alerts()[-1] == "Уже сделано."
        h.engine.dispose()
    asyncio.run(scenario())


def test_manual_trade_near_market_is_recorded_directly():
    async def scenario():
        h = Harness()
        await h.say("купил 10 AAPL по 185")          # |185-190|/190 = 2.6% -> no question
        assert len(h.trades()) == 1 and h.last_keyboard() is None
        h.engine.dispose()
    asyncio.run(scenario())


def test_undo_last_manual_trade():
    async def scenario():
        h = Harness()
        await h.say("купил 10 AAPL по 190")
        await h.say("купил 10 AAPL по 200")
        # avg = (1900 + 2000)/20 = 195
        assert h.position("AAPL").avg_cost == D("195")
        await h.say("/undo")
        assert "Отменить последнюю ручную сделку: покупка 10 AAPL по $200.00" in h.texts()[-1]
        await h.press(action_button(h, "ok"))
        # back to the first trade only: 10 @ 190
        pos = h.position("AAPL")
        assert (pos.qty, pos.avg_cost) == (D("10"), D("190"))
        assert len(h.trades()) == 1
        assert h.texts()[-1].startswith("↩️ Отменил ручную сделку")
        with h.sf() as s:
            from app.db.models import AuditLog
            row = s.scalars(select(AuditLog).where(AuditLog.event == "manual_trade_undone")).one()
            assert json.loads(row.payload_json)["price"] == "200"

        await h.say("/undo")
        await h.press(action_button(h, "ok"))
        assert h.position("AAPL") is None and h.trades() == []
        await h.say("/undo")
        assert h.texts()[-1].startswith("Ручных (внешних) сделок для отмены нет")
        h.engine.dispose()
    asyncio.run(scenario())


def test_undo_refused_when_later_sale_depends_on_it():
    async def scenario():
        h = Harness()
        await h.say("купил 10 AAPL по 190")
        await h.say("продал 10 AAPL по 195")
        await h.say("/undo")                      # undo the sale: fine
        await h.press(action_button(h, "ok"))
        assert h.position("AAPL").qty == D("10")
        h.engine.dispose()

        h = Harness()
        await h.say("купил 10 AAPL по 190")
        await h.trading.handle_trade_update(ALICE.id, fill("x", "fill", "1", "1", "1"))  # ignored
        # alpaca sale of those shares recorded through the ledger
        from app.services import ledger as L
        with h.sf() as s:
            L.record_trade(s, ALICE.id, L.TradeInput("sell", "AAPL", D("5"), D("191")),
                           source="alpaca")
            s.commit()
        await h.say("/undo")                      # last manual = the buy, a later sale needs it
        await h.press(action_button(h, "ok"))
        assert "Нельзя отменить" in h.texts()[-1]
        assert len(h.trades()) == 2
        h.engine.dispose()
    asyncio.run(scenario())


def test_reports_split_alpaca_and_external():
    from app.services.risk import RiskService, report_text as risk_text
    async def scenario():
        h = Harness(FakeBroker(cash="1000"))
        await h.say("купил 10 AAPL по 190")       # external
        rs = RiskService(h.sf, lambda tg: h.broker)
        text = risk_text(rs.report(ALICE.id))
        # 10 * 190 (avg cost, no price history) = 1900 external; Alpaca: 0 positions + 1000 cash
        assert "Счёт Alpaca: позиции $0.00 + кэш $1,000.00" in text
        assert "внешние позиции (ручной учёт, не в Alpaca): $1,900.00" in text
        assert "AAPL 65.5% (внешн.)" in text      # 1900 / 2900
        h.engine.dispose()
    asyncio.run(scenario())
