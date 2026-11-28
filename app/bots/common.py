"""Shared filters and middlewares for all role bots."""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware, Bot
from aiogram.filters import Filter
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import Message, TelegramObject

from app.core.roles import Role
from app.core.speaker import Speaker

log = logging.getLogger(__name__)

PRIVATE = "private"
REDACTED = "[redacted]"

# Alpaca key IDs (PK.../AK...) and 40-char secrets. Used to keep secrets out of
# audit_log and to catch keys pasted into the group by mistake.
_SECRET_PATTERNS = (
    re.compile(r"\b(?:PK|AK)[A-Z0-9]{14,38}\b"),
    re.compile(r"(?<![A-Za-z0-9/+])[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+])"),
)


def looks_like_secret(text: str | None) -> bool:
    return bool(text) and any(p.search(text) for p in _SECRET_PATTERNS)


class ConnectFlow(StatesGroup):
    key_id = State()
    secret = State()


CONNECT_STATES = {ConnectFlow.key_id.state, ConnectFlow.secret.state}


def is_private(message: Message) -> bool:
    return message.chat.type == PRIVATE


def chat_allowed(message: Message, allowed_chat_id: int | None) -> bool:
    return is_private(message) or (
        allowed_chat_id is not None and message.chat.id == allowed_chat_id
    )


def mentioned_usernames(message: Message) -> set[str]:
    """Lower-cased @usernames mentioned via `mention` entities (without '@')."""
    text = message.text or message.caption or ""
    entities = message.entities or message.caption_entities or []
    out = set()
    for e in entities:
        if e.type == "mention":
            out.add(e.extract_from(text).lstrip("@").lower())
    return out


class ChatAllowed(Filter):
    """Private chats + the one configured group (ALLOWED_CHAT_ID)."""

    def __init__(self, allowed_chat_id: int | None) -> None:
        self.allowed_chat_id = allowed_chat_id

    async def __call__(self, message: Message) -> bool:
        return chat_allowed(message, self.allowed_chat_id)


class IsRole(Filter):
    """Pass only updates received by the bot of the given role (role is set by RoleMiddleware)."""

    def __init__(self, role: Role) -> None:
        self.role = role

    async def __call__(self, event: TelegramObject, role: Role | None = None) -> bool:
        return role == self.role


class AddressedToMe(Filter):
    """Private chat, an @mention of this bot, or a reply to this bot's message."""

    async def __call__(self, message: Message, bot: Bot) -> bool:
        if is_private(message):
            return True
        me = await bot.me()
        if me.username and me.username.lower() in mentioned_usernames(message):
            return True
        for e in message.entities or []:
            if e.type == "text_mention" and e.user and e.user.id == bot.id:
                return True
        reply = message.reply_to_message
        return bool(reply and reply.from_user and reply.from_user.id == bot.id)


class RoleMiddleware(BaseMiddleware):
    """Outer update middleware: puts data['role'] for the receiving bot."""

    def __init__(self, speaker: Speaker) -> None:
        self.speaker = speaker

    async def __call__(self, handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
                       event: TelegramObject, data: dict[str, Any]) -> Any:
        data["role"] = self.speaker.role_of(data["bot"])
        return await handler(event, data)


class AuditMiddleware(BaseMiddleware):
    """Outer message middleware: every incoming message -> audit_log (before filters)."""

    def __init__(self, session_factory, allowed_chat_id: int | None) -> None:
        self.session_factory = session_factory
        self.allowed_chat_id = allowed_chat_id

    async def __call__(self, handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
                       event: TelegramObject, data: dict[str, Any]) -> Any:
        if isinstance(event, Message):
            redact = False
            state = data.get("state")
            if state is not None:
                try:
                    redact = await state.get_state() in CONNECT_STATES
                except Exception:
                    redact = True  # can't tell -> be safe
            self._write(event, data.get("role"), redact=redact)
        return await handler(event, data)

    def _write(self, message: Message, role: Role | None, redact: bool = False) -> None:
        from app.db.models import AuditLog

        text = message.text or message.caption
        if redact or looks_like_secret(text):
            text = REDACTED
        payload = {
            "role": str(role) if role else None,
            "chat_id": message.chat.id,
            "chat_type": message.chat.type,
            "message_id": message.message_id,
            "username": message.from_user.username if message.from_user else None,
            "text": text,
            "allowed": chat_allowed(message, self.allowed_chat_id),
        }
        try:
            with self.session_factory() as s:
                s.add(AuditLog(
                    tg_id=message.from_user.id if message.from_user else None,
                    event="message_in",
                    payload_json=json.dumps(payload, ensure_ascii=False),
                ))
                s.commit()
        except Exception:
            log.exception("audit_log write failed")
