"""Risk bot: limits, risk report, post-trade alerts.

Privacy mode is ON, so in the group Risk only sees /cmd@RiskBot, @mentions and replies.
Plain /limits and /setlimit in the group reach Trader (privacy OFF), which calls the
helpers below and lets Risk answer through the speaker.
"""
from __future__ import annotations

import asyncio
import logging
import re

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from app.bots._role_bot import subscribe_mentions, subscribe_ping_all
from app.bots.common import ChatAllowed, IsRole, is_private
from app.core import events
from app.core.parser.router import ParserRouter
from app.core.roles import Role
from app.core.speaker import Speaker
from app.services.risk import RiskService, limits_text, report_text

log = logging.getLogger(__name__)

ROLE = Role.RISK
REPORT_WORDS = re.compile(r"(отч[её]т|report|сводк|риск|risk|var)", re.IGNORECASE)
NOT_READY = "🛡 Риск-движок сейчас недоступен."
HELP = ("🛡 Я Риск-менеджер. Умею:\n"
        "• @-упоминание со словом «отчёт» — полная риск-сводка (веса, сектора, VaR, просадка)\n"
        "• /limits — текущие лимиты\n"
        "• /setlimit на бумагу 30% [жёсткий] — изменить лимит\n"
        "Перед каждым ордером проверяю лимиты: жёсткий — блокирую, мягкий — предупреждаю.")


def _pong(role: Role) -> str:
    from app.bots.trader import pong_text
    return pong_text(role)


async def report_reply(risk: RiskService | None, tg_id: int) -> str:
    if risk is None:
        return NOT_READY
    try:
        rep = await asyncio.to_thread(risk.report, tg_id)
    except Exception:
        log.exception("risk report failed for %s", tg_id)
        return "❌ Не удалось построить риск-сводку."
    risk.remember(tg_id, rep)
    return report_text(rep)


async def limits_reply(risk: RiskService | None, tg_id: int) -> str:
    if risk is None:
        return NOT_READY
    return limits_text(await asyncio.to_thread(risk.get_limits, tg_id))


async def apply_set_limit(risk: RiskService | None, tg_id: int, intent) -> str:
    if risk is None:
        return NOT_READY
    rule = await asyncio.to_thread(risk.set_limit, tg_id, intent.type, intent.value, intent.hard)
    return f"🛡 Лимит обновлён: {rule.describe()}"


async def setlimit_reply(risk: RiskService | None, parser: ParserRouter, tg_id: int,
                         args: str | None) -> str:
    args = (args or "").strip()
    if not args:
        return "Пример: /setlimit на бумагу 30% или /setlimit жёсткий на сектор 60%"
    text = args if re.search(r"лимит|limit", args, re.IGNORECASE) else f"лимит {args}"
    res = await parser.aparse(text)
    if res.clarify is not None:
        return "❓ " + res.clarify.question
    if res.ok and res.intent.intent == "set_limit":
        return await apply_set_limit(risk, tg_id, res.intent)
    return "Не понял лимит. Пример: /setlimit на бумагу 30% жёсткий"


def build_router(allowed_chat_id: int | None, bus: events.EventBus, speaker: Speaker,
                 risk: RiskService | None = None, parser: ParserRouter | None = None) -> Router:
    parser = parser or ParserRouter("rules")
    router = Router(name=ROLE.value)
    router.message.filter(IsRole(ROLE), ChatAllowed(allowed_chat_id))

    def addressed(message: Message, command: CommandObject) -> bool:
        # plain commands in the group are handled by Trader -> no double answers
        return is_private(message) or command.mention is not None

    @router.message(Command("ping"))
    async def ping(message: Message, command: CommandObject) -> None:
        if addressed(message, command):
            await message.answer(_pong(ROLE))

    @router.message(Command("limits"))
    async def limits(message: Message, command: CommandObject) -> None:
        if addressed(message, command):
            await message.answer(await limits_reply(risk, message.from_user.id))

    @router.message(Command("setlimit"))
    async def setlimit(message: Message, command: CommandObject) -> None:
        if addressed(message, command):
            await message.answer(await setlimit_reply(risk, parser, message.from_user.id,
                                                      command.args))

    # group text reaches Risk through Trader's MENTION relay; here only private chats
    @router.message(F.text, ~F.text.startswith("/"), F.chat.type == "private")
    async def private_text(message: Message) -> None:
        await message.answer(await mention_reply(risk, message.from_user.id, message.text))

    return router


async def mention_reply(risk: RiskService | None, tg_id: int, text: str) -> str:
    text = re.sub(r"@\w+", " ", text)   # the bot's own @RiskBot contains "risk"
    if REPORT_WORDS.search(text):
        return await report_reply(risk, tg_id)
    return HELP


def register_subscriptions(bus: events.EventBus, speaker: Speaker,
                           risk: RiskService | None = None) -> None:
    subscribe_ping_all(ROLE, bus, speaker)

    async def reply(tg_id: int, text: str) -> str:
        return await mention_reply(risk, tg_id, text)

    subscribe_mentions(ROLE, bus, speaker, reply)

    async def on_demo_event(payload: events.Payload) -> None:
        await speaker.say(
            ROLE, payload["chat_id"],
            f"🛡 Риск-менеджер: получил demo_event от {payload.get('user_name')}. "
            "Проверка рисков — ок (тест).",
        )

    bus.subscribe(events.DEMO_EVENT, on_demo_event)

    if risk is None:
        return

    async def on_order_filled(payload: events.Payload) -> None:
        tg_id, chat_id = payload.get("tg_id"), payload.get("chat_id")
        if tg_id is None or chat_id is None:
            return
        try:
            text = await asyncio.to_thread(risk.post_trade_message, tg_id)
        except Exception:
            log.exception("post-trade risk check failed for %s", tg_id)
            return
        if text:
            await speaker.say(ROLE, chat_id, "После сделки по " + str(payload.get("symbol"))
                              + ":\n" + text)

    on_order_filled.__qualname__ = "risk.on_order_filled"
    bus.subscribe(events.ORDER_FILLED, on_order_filled)
