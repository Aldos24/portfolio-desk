"""Send messages on behalf of any role bot.

Telegram errors are logged and swallowed (return None) so a failed send never
crashes a handler or an event subscriber.
"""
from __future__ import annotations

import logging
from typing import Any

from aiogram import Bot
from aiogram.exceptions import TelegramForbiddenError
from aiogram.types import Message

from app.core.roles import Role

log = logging.getLogger(__name__)


class Speaker:
    def __init__(self) -> None:
        self._bots: dict[Role, Bot] = {}
        self.usernames: dict[Role, str] = {}

    def register(self, role: Role, bot: Bot) -> None:
        self._bots[role] = bot

    def clear(self) -> None:
        self._bots.clear()
        self.usernames.clear()

    def bot(self, role: Role) -> Bot:
        try:
            return self._bots[role]
        except KeyError:
            raise KeyError(f"bot for role {role!s} is not registered") from None

    @property
    def bots(self) -> dict[Role, Bot]:
        return dict(self._bots)

    def role_of(self, bot: Bot) -> Role | None:
        for role, b in self._bots.items():
            if b.id == bot.id:
                return role
        return None

    async def load_identities(self) -> dict[Role, str]:
        """Fetch @usernames of all registered bots (getMe, cached by aiogram)."""
        for role, bot in self._bots.items():
            me = await bot.me()
            self.usernames[role] = me.username or ""
        return dict(self.usernames)

    def other_usernames(self, role: Role) -> set[str]:
        return {u.lower() for r, u in self.usernames.items() if r != role and u}

    async def say(self, role: Role, chat_id: int, text: str, **kwargs: Any) -> Message | None:
        try:
            bot = self.bot(role)
            return await bot.send_message(chat_id=chat_id, text=text, **kwargs)
        except TelegramForbiddenError as exc:
            # A bot can't write first to a user who never pressed Start on it.
            # In a private chat, deliver through Trader (the user talks to it) with a hint.
            if chat_id > 0 and role != Role.TRADER and Role.TRADER in self._bots:
                log.warning("say(%s, %s) forbidden, relaying via trader", role, chat_id)
                name = self.usernames.get(role)
                hint = (f"\n\n(Чтобы {role.title_ru} писал тебе сам, открой @{name} и нажми Start.)"
                        if name else "")
                return await self.say(Role.TRADER, chat_id,
                                      f"[{role.title_ru}]\n{text}{hint}", **kwargs)
            log.error("say(%s, %s) failed: %r", role, chat_id, exc)
            return None
        except Exception as exc:  # other TelegramAPIError, network, unregistered role
            log.error("say(%s, %s) failed: %r", role, chat_id, exc)
            return None


    async def send_photo(self, role: Role, chat_id: int, png: bytes,
                         caption: str | None = None, filename: str = "chart.png") -> Message | None:
        from aiogram.types import BufferedInputFile

        try:
            return await self.bot(role).send_photo(
                chat_id=chat_id, photo=BufferedInputFile(png, filename=filename),
                caption=caption)
        except TelegramForbiddenError:
            if chat_id > 0 and role != Role.TRADER and Role.TRADER in self._bots:
                return await self.send_photo(Role.TRADER, chat_id, png,
                                             f"[{role.title_ru}] {caption or ''}", filename)
            log.error("send_photo(%s, %s) forbidden", role, chat_id)
            return None
        except Exception as exc:
            log.error("send_photo(%s, %s) failed: %r", role, chat_id, exc)
            return None


speaker = Speaker()


async def say(role: Role, chat_id: int, text: str, **kwargs: Any) -> Message | None:
    return await speaker.say(role, chat_id, text, **kwargs)
