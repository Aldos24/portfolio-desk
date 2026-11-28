"""Trader order flow UI: pre-trade summary, ✅/❌ confirmation (60 s), submission, fill messages.

Double-press safety: a pending order switches state synchronously (no await in between)
on the first press, so a second press sees it is no longer 'pending'. On top of that the
orders table has UNIQUE(client_order_id) and Alpaca rejects a reused client_order_id.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

from aiogram import Bot, F, Router
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from app.adapters.alpaca_client import (
    AlpacaAuthError,
    AlpacaUnavailable,
    LiveTradingForbidden,
    OrderRejected,
)
from app.core import events
from app.core.parser.router import describe
from app.core.parser.schemas import PlaceOrder, RecordTrade
from app.core.roles import Role
from app.core.speaker import Speaker
from app.services import ledger
from app.services.accounts import KeysUnreadable, NotConnected
from app.services.trading import PreTradeResult, TradingService

log = logging.getLogger(__name__)

CONFIRM_TIMEOUT_S = 60
LOCAL_TZ = ZoneInfo("Asia/Almaty")
CB_PREFIX = "ord"
ACTION_PREFIX = "act"


def money(v: Decimal | None) -> str:
    return "—" if v is None else f"${v:,.2f}"


def qty_s(v: Decimal | None) -> str:
    return "—" if v is None else format(v.normalize(), "f")


def local_time(dt: datetime | None) -> str:
    if dt is None:
        return "—"
    return dt.astimezone(LOCAL_TZ).strftime("%d.%m %H:%M") + " (Алматы)"


@dataclass
class PendingOrder:
    token: str
    tg_id: int
    chat_id: int
    intent: PlaceOrder
    client_order_id: str
    raw_text: str | None
    created: float = field(default_factory=time.monotonic)
    state: str = "pending"          # pending | submitting | done | cancelled | expired
    message_id: int | None = None
    timer: asyncio.Task | None = None


@dataclass
class PendingAction:
    token: str
    tg_id: int
    chat_id: int
    on_ok: object                   # async callable run on confirm
    cancel_text: str
    created: float = field(default_factory=time.monotonic)
    state: str = "pending"          # pending | done | cancelled | expired
    message_id: int | None = None


class PendingOrders:
    def __init__(self) -> None:
        self._items: dict[str, PendingOrder] = {}

    def add(self, p: PendingOrder) -> None:
        self._items[p.token] = p

    def get(self, token: str) -> PendingOrder | None:
        return self._items.get(token)

    def __len__(self) -> int:
        return len(self._items)


def keyboard(token: str, market_open: bool) -> InlineKeyboardMarkup:
    ok = "✅ Отправить" if market_open else "✅ Поставить на открытие"
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text=ok, callback_data=f"{CB_PREFIX}:ok:{token}"),
        InlineKeyboardButton(text="❌ Отмена", callback_data=f"{CB_PREFIX}:no:{token}"),
    ]])


def pretrade_text(r: PreTradeResult, timeout_s: int) -> str:
    i = r.intent
    lines = [f"🧾 Заявка: {describe(i)}"]
    if r.quote is not None:
        lines.append(f"Котировка {i.symbol}: bid {money(r.quote.bid)} / ask {money(r.quote.ask)}")
    if r.est_cost is not None:
        lines.append(f"Оценка суммы: ~{money(r.est_cost)}")
    if r.buying_power is not None:
        lines.append(f"Buying power: {money(r.buying_power)}")
    if r.position_qty is not None:
        lines.append(f"Позиция {i.symbol} на счёте: {qty_s(r.position_qty)}")
    if r.clock is not None:
        lines.append("Рынок: открыт" if r.clock.is_open
                     else f"Рынок: закрыт, откроется {local_time(r.clock.next_open)}")
    for w in r.warnings:
        lines.append("⚠️ " + w)
    if r.problems:
        lines.append("")
        lines.append("⛔ Ордер не отправлен:")
        lines.extend("• " + p for p in r.problems)
        return "\n".join(lines)
    lines.append("🛡 Риск-проверка: мягкий лимит превышен (см. ⚠️ выше)"
                 if r.risk is not None and r.risk.warnings else "🛡 Риск-проверка: ок")
    lines.append("")
    lines.append(f"Подтверди в течение {timeout_s} с." if r.market_open else
                 f"Поставить ордер на открытие рынка или отменить? ({timeout_s} с)")
    return "\n".join(lines)


def fill_text(p: dict) -> str:
    verb = "Куплено" if p["side"] == "buy" else "Продано"
    head = "🟡 Частичное исполнение" if p.get("partial") else "✅ Ордер исполнен"
    lines = [f"{head}: {verb} {qty_s(p['qty'])} {p['symbol']} по {money(p['price'])}"]
    if p.get("partial") and p.get("order_qty") is not None:
        lines.append(f"Исполнено {qty_s(p['filled_qty'])} из {qty_s(p['order_qty'])}")
    if p.get("position_qty") is not None:
        lines.append(f"Позиция в учёте: {qty_s(p['position_qty'])} {p['symbol']}, "
                     f"средняя {money(p['avg_cost'])}")
    elif p.get("source") == "alpaca":
        lines.append("⚠️ Локальный учёт расходится с Alpaca — позиция будет сверена позже.")
    if p.get("realized_pnl"):
        lines.append(f"Реализованный P&L: {money(p['realized_pnl'])}")
    return "\n".join(lines)


UPDATE_TEXT = {
    "rejected": "❌ Alpaca отклонила ордер {symbol}.",
    "canceled": "🚫 Ордер {symbol} отменён.",
    "expired": "⌛ Ордер {symbol} истёк и не был исполнен.",
}


def manual_text(intent: RecordTrade, res: ledger.TradeResult) -> str:
    lines = [f"📝 Записал внешнюю сделку (в Alpaca не отправлялась): "
             f"{describe(intent).split(': ', 1)[-1]}"]
    pos = res.position
    if pos.is_flat:
        lines.append(f"Позиция {intent.symbol} закрыта.")
    else:
        lines.append(f"Позиция в учёте: {qty_s(pos.qty)} {pos.symbol}, средняя {money(pos.avg_cost)}")
    if intent.side == "sell":
        lines.append(f"Реализованный P&L: {money(res.realized_pnl)}")
    return "\n".join(lines)


ALPACA_ERRORS = (
    (KeysUnreadable, "⚠️ Сохранённые ключи не читаются. Подключи счёт заново: /connect в личке."),
    (NotConnected, "Сначала подключи paper-счёт Alpaca: напиши мне в личку /connect."),
    (LiveTradingForbidden, "⛔ Live-торговля запрещена, работаю только с paper."),
    (AlpacaAuthError, "⚠️ Alpaca не принимает сохранённые ключи. Подключи заново: /connect в личке."),
    (AlpacaUnavailable, "❌ Alpaca сейчас недоступна. Ордер не отправлен, попробуй позже."),
)


def error_text(exc: Exception) -> str:
    for cls, text in ALPACA_ERRORS:
        if isinstance(exc, cls):
            return text
    return "❌ Внутренняя ошибка, ордер не отправлен."


class OrderFlow:
    def __init__(self, trading: TradingService, speaker: Speaker,
                 timeout_s: float = CONFIRM_TIMEOUT_S) -> None:
        self.trading = trading
        self.speaker = speaker
        self.timeout_s = timeout_s
        self.pending = PendingOrders()
        self.actions: dict[str, PendingAction] = {}

    # --- PlaceOrder: steps 2-4 ----------------------------------------------------

    async def start(self, message: Message, intent: PlaceOrder, bot: Bot) -> None:
        tg_id, chat_id = message.from_user.id, message.chat.id
        try:
            r = await asyncio.to_thread(self.trading.pre_trade, tg_id, intent)
        except Exception as exc:
            if not isinstance(exc, (NotConnected, AlpacaAuthError, AlpacaUnavailable,
                                    LiveTradingForbidden)):
                log.exception("pre-trade failed for %s", tg_id)
            await message.answer(error_text(exc))
            return
        if not r.ok:
            await message.answer(pretrade_text(r, int(self.timeout_s)))
            return
        p = PendingOrder(token=uuid.uuid4().hex[:16], tg_id=tg_id, chat_id=chat_id,
                         intent=intent, client_order_id=str(uuid.uuid4()),
                         raw_text=message.text)
        self.pending.add(p)
        sent = await message.answer(pretrade_text(r, int(self.timeout_s)),
                                    reply_markup=keyboard(p.token, r.market_open))
        p.message_id = sent.message_id if sent else None
        p.timer = asyncio.create_task(self._expire_later(p, bot))

    def _expired(self, p: PendingOrder) -> bool:
        return time.monotonic() - p.created > self.timeout_s

    async def _expire_later(self, p: PendingOrder, bot: Bot) -> None:
        await asyncio.sleep(self.timeout_s)
        if p.state == "pending":
            p.state = "expired"
            await self._edit(bot, p, f"⌛ Время на подтверждение вышло ({int(self.timeout_s)} с). "
                                     f"Ордер не отправлен.\n{describe(p.intent)}")

    async def _edit(self, bot: Bot, p: PendingOrder, text: str) -> None:
        if p.message_id is None:
            return
        try:
            await bot.edit_message_text(text=text, chat_id=p.chat_id, message_id=p.message_id,
                                        reply_markup=None)
        except Exception as exc:
            log.warning("edit confirmation message failed: %r", exc)

    # --- step 4 -> 5: button press --------------------------------------------------

    async def on_button(self, cb: CallbackQuery, bot: Bot) -> None:
        try:
            _, action, token = (cb.data or "").split(":", 2)
        except ValueError:
            await cb.answer()
            return
        p = self.pending.get(token)
        if p is None:
            await cb.answer("Заявка не найдена или устарела.", show_alert=True)
            return
        if cb.from_user.id != p.tg_id:
            await cb.answer("Подтвердить или отменить может только автор заявки.", show_alert=True)
            return
        if p.state == "pending" and self._expired(p):
            p.state = "expired"
        if p.state != "pending":
            await cb.answer({
                "submitting": "Уже отправляю ордер…",
                "done": "Ордер уже отправлен — повторно не отправляю.",
                "cancelled": "Заявка уже отменена.",
                "expired": "Время на подтверждение вышло.",
            }[p.state], show_alert=True)
            return

        # --- state switch happens before any await: double press is a no-op ---
        p.state = "submitting" if action == "ok" else "cancelled"
        if p.timer is not None:
            p.timer.cancel()

        if action != "ok":
            await cb.answer("Отменено")
            await self._edit(bot, p, f"❌ Отменено. {describe(p.intent)}")
            return

        await cb.answer("Отправляю…")
        await self._edit(bot, p, f"⏳ Отправляю в Alpaca: {describe(p.intent)}")
        try:
            sub = await asyncio.to_thread(self.trading.submit, p.tg_id, p.chat_id, p.intent,
                                          p.client_order_id, p.raw_text)
        except OrderRejected as exc:
            p.state = "done"
            await self._edit(bot, p, f"❌ Alpaca отклонила ордер: {exc.reason}\n{describe(p.intent)}")
            return
        except Exception as exc:
            p.state = "done"
            if not isinstance(exc, (AlpacaAuthError, AlpacaUnavailable, NotConnected)):
                log.exception("submit failed")
            await self._edit(bot, p, error_text(exc) + f"\n{describe(p.intent)}")
            return
        p.state = "done"
        await self._edit(bot, p, f"📨 Ордер отправлен в Alpaca (статус: {sub.status}).\n"
                                 f"{describe(p.intent)}\nСообщу, когда исполнится.")

    # --- RecordTrade --------------------------------------------------------------

    async def record_manual(self, message: Message, intent: RecordTrade, bus: events.EventBus,
                            bot: Bot | None = None) -> None:
        """Record an external trade; ask first if the price is far from the market."""
        tg_id, chat_id = message.from_user.id, message.chat.id
        try:
            off = await asyncio.to_thread(self.trading.price_deviation, tg_id, intent)
        except Exception:
            log.exception("price check failed")
            off = None
        if off is None:
            await self._do_record(tg_id, chat_id, intent, bus)
            return
        ref, dev = off
        when = f" на {intent.date:%d.%m}" if intent.date else ""
        text = (f"⚠️ Цена {money(intent.price)} отличается от рынка ({money(ref)}{when}) "
                f"на {float(dev) * 100:.0f}%.\n{describe(intent)}\n"
                f"Это внешняя сделка: в Alpaca ничего не отправляется, она только попадёт в учёт "
                f"и повлияет на P&L. Записать?")

        async def on_ok() -> None:
            await self._do_record(tg_id, chat_id, intent, bus)

        await self._ask(message, text, "✅ Записать", on_ok, "Не записываю.")

    async def _do_record(self, tg_id: int, chat_id: int, intent: RecordTrade,
                         bus: events.EventBus) -> None:
        try:
            res = await asyncio.to_thread(self.trading.record_manual, tg_id, intent)
        except ledger.OversellError:
            await self.speaker.say(Role.TRADER, chat_id,
                                   f"⚠️ Нельзя записать продажу {qty_s(intent.qty)} {intent.symbol}: "
                                   "в учёте нет столько акций (шорты запрещены).")
            return
        except Exception:
            log.exception("manual trade failed for %s", tg_id)
            await self.speaker.say(Role.TRADER, chat_id, "❌ Не удалось записать сделку.")
            return
        await self.speaker.say(Role.TRADER, chat_id, manual_text(intent, res))
        await bus.publish(events.ORDER_FILLED, {
            "tg_id": tg_id, "chat_id": chat_id, "symbol": intent.symbol,
            "side": intent.side, "qty": intent.qty, "price": intent.price, "source": "manual",
            "position_qty": res.position.qty, "avg_cost": res.position.avg_cost,
            "realized_pnl": res.realized_pnl, "partial": False,
        })

    # --- /undo -------------------------------------------------------------------------

    async def undo(self, message: Message, bus: events.EventBus) -> None:
        tg_id, chat_id = message.from_user.id, message.chat.id
        t = await asyncio.to_thread(self.trading.last_manual_trade, tg_id)
        if t is None:
            await message.answer("Ручных (внешних) сделок для отмены нет. "
                                 "Ордера Alpaca отменяются в самом Alpaca.")
            return
        side = "покупка" if t.side == "buy" else "продажа"
        desc = (f"{side} {qty_s(t.qty)} {t.symbol} по {money(t.price)}"
                + (f", комиссия {money(t.fees)}" if t.fees else "") + f" от {t.ts:%d.%m.%Y}")

        async def on_ok() -> None:
            try:
                pos = await asyncio.to_thread(self.trading.undo_manual, tg_id, t.id)
            except ledger.OversellError:
                await self.speaker.say(Role.TRADER, chat_id,
                                       "⚠️ Нельзя отменить: по этим акциям есть более поздние "
                                       "продажи. Сначала отмени их.")
                return
            except LookupError:
                await self.speaker.say(Role.TRADER, chat_id, "Сделка уже удалена.")
                return
            tail = (f"Позиция {t.symbol}: {qty_s(pos.qty)}, средняя {money(pos.avg_cost)}"
                    if pos else f"Позиции {t.symbol} в учёте больше нет.")
            await self.speaker.say(Role.TRADER, chat_id,
                                   f"↩️ Отменил ручную сделку: {desc}.\n{tail}")
            await bus.publish(events.ORDER_FILLED, {
                "tg_id": tg_id, "chat_id": chat_id, "symbol": t.symbol, "side": t.side,
                "qty": t.qty, "price": t.price, "source": "manual_undo", "partial": False})

        await self._ask(message, f"↩️ Отменить последнюю ручную сделку: {desc}?",
                        "✅ Отменить сделку", on_ok, "Оставляю как есть.")

    # --- generic confirmation for non-order actions ------------------------------------

    async def _ask(self, message: Message, text: str, ok_label: str, on_ok,
                   cancel_text: str) -> None:
        a = PendingAction(token=uuid.uuid4().hex[:16], tg_id=message.from_user.id,
                          chat_id=message.chat.id, on_ok=on_ok, cancel_text=cancel_text)
        self.actions[a.token] = a
        kb = InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text=ok_label, callback_data=f"{ACTION_PREFIX}:ok:{a.token}"),
            InlineKeyboardButton(text="❌ Отмена", callback_data=f"{ACTION_PREFIX}:no:{a.token}"),
        ]])
        sent = await message.answer(text + f"\n({int(self.timeout_s)} с на ответ)",
                                    reply_markup=kb)
        a.message_id = sent.message_id if sent else None

    async def on_action_button(self, cb: CallbackQuery, bot: Bot) -> None:
        try:
            _, action, token = (cb.data or "").split(":", 2)
        except ValueError:
            await cb.answer()
            return
        a = self.actions.get(token)
        if a is None:
            await cb.answer("Запрос не найден или устарел.", show_alert=True)
            return
        if cb.from_user.id != a.tg_id:
            await cb.answer("Ответить может только автор запроса.", show_alert=True)
            return
        if a.state == "pending" and time.monotonic() - a.created > self.timeout_s:
            a.state = "expired"
        if a.state != "pending":
            await cb.answer({"done": "Уже сделано.", "cancelled": "Уже отменено.",
                             "expired": "Время на ответ вышло."}.get(a.state, "Уже обработано."),
                            show_alert=True)
            return
        a.state = "done" if action == "ok" else "cancelled"    # before any await
        await cb.answer()
        if a.message_id is not None:
            try:
                await bot.edit_message_reply_markup(chat_id=a.chat_id, message_id=a.message_id,
                                                    reply_markup=None)
            except Exception:
                pass
        if action == "ok":
            await a.on_ok()
        else:
            await self.speaker.say(Role.TRADER, a.chat_id, a.cancel_text)


def register_callbacks(router: Router, flow: OrderFlow, role_filter) -> None:
    @router.callback_query(role_filter, F.data.startswith(f"{CB_PREFIX}:"))
    async def order_button(cb: CallbackQuery, bot: Bot) -> None:
        await flow.on_button(cb, bot)

    @router.callback_query(role_filter, F.data.startswith(f"{ACTION_PREFIX}:"))
    async def action_button(cb: CallbackQuery, bot: Bot) -> None:
        await flow.on_action_button(cb, bot)


def subscribe_fill_messages(bus: events.EventBus, speaker: Speaker) -> None:
    async def on_filled(p: events.Payload) -> None:
        if p.get("source") != "alpaca" or p.get("chat_id") is None:
            return   # manual trades are answered directly by the handler
        await speaker.say(Role.TRADER, p["chat_id"], fill_text(p))

    async def on_update(p: events.Payload) -> None:
        text = UPDATE_TEXT.get(p.get("event"))
        if text and p.get("chat_id") is not None:
            await speaker.say(Role.TRADER, p["chat_id"], text.format(symbol=p["symbol"]))

    on_filled.__qualname__ = "trader.on_order_filled"
    on_update.__qualname__ = "trader.on_order_update"
    bus.subscribe(events.ORDER_FILLED, on_filled)
    bus.subscribe(events.ORDER_UPDATE, on_update)
