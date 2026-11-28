"""Analyst bot: DCF valuation, assumption overrides (new version each time), fill reminders.

Group text reaches Analyst through Trader (privacy mode): «оцени MSFT» / «MSFT wacc 9%»
are parsed by Trader, and «@Analyst оцени MSFT» is relayed via events.MENTION.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from decimal import Decimal

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from app.bots._role_bot import subscribe_ping_all
from app.bots.common import ChatAllowed, IsRole, is_private
from app.core import events
from app.core.parser.router import ParserRouter
from app.core.roles import Role
from app.core.speaker import Speaker
from app.services import valuation as val

log = logging.getLogger(__name__)

ROLE = Role.ANALYST
REPLY = ("📊 Я Аналитик. Умею:\n"
         "• «оцени MSFT» или /value MSFT — DCF: целевая цена, апсайд, допущения, "
         "предупреждения, таблица чувствительности\n"
         "• «MSFT wacc 9%», «MSFT g 2%», «маржа MSFT 40%», «MSFT ronic 15%» — меняю допущение, "
         "сохраняю новую версию и пересчитываю\n"
         "После сделки по бумаге с оценкой напоминаю целевую цену.")
NOT_READY = "📊 Оценка компаний сейчас недоступна."


async def value_reply(valuation, tg_id: int, symbol: str,
                      override: tuple[str, Decimal] | None = None, llm=None) -> str:
    """HTML text with the valuation, or a user-facing error."""
    from app.adapters.edgar import SecUnavailable
    from app.services.fundamentals import ValuationDataError

    if valuation is None:
        return NOT_READY
    try:
        out = await asyncio.to_thread(valuation.value, tg_id, symbol, override)
    except (ValuationDataError, val.ValuationError) as exc:
        return "📊 " + val.html_escape(exc.message)
    except SecUnavailable as exc:
        return ("📊 SEC EDGAR недоступен или не настроен (SEC_USER_AGENT в .env): "
                + val.html_escape(str(exc)))
    except Exception:
        log.exception("valuation of %s failed", symbol)
        return f"❌ Не удалось оценить {symbol}."
    explain = val.explanation(out.symbol, out.result, out.current)
    if llm is not None:
        from app.core.parser.llm import paraphrase
        explain = await asyncio.to_thread(paraphrase, llm, explain) or explain
    return val.valuation_text(out.symbol, out.version, out.result, out.current, out.table,
                              out.overrides, out.notes, explain, out.implied_growth)


async def handle_intent(speaker: Speaker, valuation, chat_id: int, tg_id: int, intent,
                        llm=None) -> None:
    """value_company / set_assumption -> Analyst answers in the chat."""
    if intent.intent == "set_assumption":
        override = (intent.key, intent.value)
        await speaker.say(ROLE, chat_id, f"⏳ {intent.symbol}: {val.KEY_TITLES[intent.key]} → "
                          f"{float(intent.value) if intent.key == 'beta' else val.pct(intent.value)}"
                          ", пересчитываю…")
    else:
        override = None
        await speaker.say(ROLE, chat_id, f"⏳ Считаю DCF для {intent.symbol}…")
    text = await value_reply(valuation, tg_id, intent.symbol, override, llm)
    await speaker.say(ROLE, chat_id, text, parse_mode="HTML")


async def handle_text(speaker, valuation, parser: ParserRouter, chat_id: int, tg_id: int,
                      text: str, llm=None) -> None:
    clean = re.sub(r"@\w+", " ", text or "")
    res = await parser.aparse(clean)
    if res.ok and res.intent.intent in ("value_company", "set_assumption"):
        await handle_intent(speaker, valuation, chat_id, tg_id, res.intent, llm)
    elif res.clarify is not None and res.clarify.intent in ("value_company", "set_assumption"):
        await speaker.say(ROLE, chat_id, "❓ " + res.clarify.question)
    else:
        await speaker.say(ROLE, chat_id, REPLY)


def build_router(allowed_chat_id: int | None, bus: events.EventBus, speaker: Speaker,
                 valuation=None, parser: ParserRouter | None = None, llm=None) -> Router:
    parser = parser or ParserRouter("rules")
    router = Router(name=ROLE.value)
    router.message.filter(IsRole(ROLE), ChatAllowed(allowed_chat_id))

    def addressed(message: Message, command: CommandObject) -> bool:
        return is_private(message) or command.mention is not None

    @router.message(Command("ping"))
    async def ping(message: Message, command: CommandObject) -> None:
        if addressed(message, command):
            from app.bots.trader import pong_text
            await message.answer(pong_text(ROLE))

    @router.message(Command("value"))
    async def value_cmd(message: Message, command: CommandObject) -> None:
        if addressed(message, command):
            await handle_text(speaker, valuation, parser, message.chat.id, message.from_user.id,
                              f"оцени {command.args or ''}", llm)

    @router.message(F.text, ~F.text.startswith("/"), F.chat.type == "private")
    async def private_text(message: Message) -> None:
        await handle_text(speaker, valuation, parser, message.chat.id, message.from_user.id,
                          message.text, llm)

    return router


def register_subscriptions(bus: events.EventBus, speaker: Speaker, valuation=None,
                           parser: ParserRouter | None = None, llm=None) -> None:
    parser = parser or ParserRouter("rules")
    subscribe_ping_all(ROLE, bus, speaker)

    async def on_mention(payload: events.Payload) -> None:
        if payload.get("role") == ROLE.value:
            await handle_text(speaker, valuation, parser, payload["chat_id"], payload["tg_id"],
                              payload.get("text") or "", llm)

    async def on_order_filled(payload: events.Payload) -> None:
        if valuation is None or payload.get("source") == "manual_undo":
            return
        tg_id, chat_id, sym = payload.get("tg_id"), payload.get("chat_id"), payload.get("symbol")
        if tg_id is None or chat_id is None or not sym:
            return
        row = await asyncio.to_thread(valuation.latest, tg_id, sym)
        if row is None:
            return
        res = json.loads(row.result_json or "{}")
        target = Decimal(res.get("price", "0"))
        if target <= 0 or res.get("meaningful") is False:
            return
        price = payload.get("price")
        line = (f"📊 Напоминание: по последней оценке {sym} (версия {row.version}, "
                f"{row.created_at:%d.%m.%Y}) целевая цена {val.money(target)}.")
        if price:
            up = target / Decimal(str(price)) - 1
            line += f" Цена сделки {val.money(Decimal(str(price)))} → апсайд {float(up) * 100:+.1f}%."
        await speaker.say(ROLE, chat_id, line)

    on_mention.__qualname__ = "analyst.on_mention"
    on_order_filled.__qualname__ = "analyst.on_order_filled"
    bus.subscribe(events.MENTION, on_mention)
    bus.subscribe(events.ORDER_FILLED, on_order_filled)
