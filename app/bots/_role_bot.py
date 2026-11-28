"""Common router for the passive role bots (Risk, Analyst, Reporter).

They react only to commands addressed to them and to @mentions / replies (privacy mode ON).
"""
from __future__ import annotations

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from app.bots.common import AddressedToMe, ChatAllowed, IsRole, is_private
from app.bots.trader import pong_text
from app.core import events
from app.core.roles import Role
from app.core.speaker import Speaker


def build_role_router(role: Role, allowed_chat_id: int | None, mention_reply: str) -> Router:
    router = Router(name=role.value)
    router.message.filter(IsRole(role), ChatAllowed(allowed_chat_id))

    @router.message(Command("ping"))
    async def ping(message: Message, command: CommandObject) -> None:
        # Plain /ping in the group is answered via Trader's PING_ALL roll call,
        # so answer directly only in private or for /ping@this_bot.
        if is_private(message) or command.mention is not None:
            await message.answer(pong_text(role))

    @router.message(F.text, ~F.text.startswith("/"), AddressedToMe())
    async def mentioned(message: Message) -> None:
        await message.answer(mention_reply)

    return router


def subscribe_ping_all(role: Role, bus: events.EventBus, speaker: Speaker) -> None:
    async def on_ping_all(payload: events.Payload) -> None:
        await speaker.say(role, payload["chat_id"], pong_text(role))

    on_ping_all.__qualname__ = f"{role.value}.on_ping_all"
    bus.subscribe(events.PING_ALL, on_ping_all)
