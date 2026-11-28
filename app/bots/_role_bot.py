"""Common router for the passive role bots (Risk, Analyst, Reporter).

Privacy mode is ON for them, so in the group they don't reliably receive plain commands
or @mentions. Trader (privacy OFF) relays group text addressed to them via events.MENTION;
the bots themselves answer free text only in private chats (no double answers).
"""
from __future__ import annotations

from typing import Awaitable, Callable

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from app.bots.common import ChatAllowed, IsRole, is_private
from app.core import events
from app.core.roles import Role
from app.core.speaker import Speaker

MentionHandler = Callable[[int, str], Awaitable[str]]   # (tg_id, text) -> reply


def _pong(role: Role) -> str:
    from app.bots.trader import pong_text
    return pong_text(role)


def build_role_router(role: Role, allowed_chat_id: int | None, mention_reply: str) -> Router:
    router = Router(name=role.value)
    router.message.filter(IsRole(role), ChatAllowed(allowed_chat_id))

    @router.message(Command("ping"))
    async def ping(message: Message, command: CommandObject) -> None:
        # Plain /ping in the group is answered via Trader's PING_ALL roll call,
        # so answer directly only in private or for /ping@this_bot.
        if is_private(message) or command.mention is not None:
            await message.answer(_pong(role))

    @router.message(F.text, ~F.text.startswith("/"), F.chat.type == "private")
    async def private_text(message: Message) -> None:
        await message.answer(mention_reply)

    return router


def subscribe_ping_all(role: Role, bus: events.EventBus, speaker: Speaker) -> None:
    async def on_ping_all(payload: events.Payload) -> None:
        await speaker.say(role, payload["chat_id"], _pong(role))

    on_ping_all.__qualname__ = f"{role.value}.on_ping_all"
    bus.subscribe(events.PING_ALL, on_ping_all)


def subscribe_mentions(role: Role, bus: events.EventBus, speaker: Speaker,
                       reply: MentionHandler) -> None:
    """Answer group text relayed by Trader for this role."""
    async def on_mention(payload: events.Payload) -> None:
        if payload.get("role") != role.value:
            return
        text = await reply(payload.get("tg_id"), payload.get("text") or "")
        if text:
            await speaker.say(role, payload["chat_id"], text)

    on_mention.__qualname__ = f"{role.value}.on_mention"
    bus.subscribe(events.MENTION, on_mention)


def static_reply(text: str) -> MentionHandler:
    async def reply(tg_id: int, _text: str) -> str:
        return text
    return reply
