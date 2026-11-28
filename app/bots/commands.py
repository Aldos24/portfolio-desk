"""Telegram command menus (the list shown after typing "/"), registered at startup."""
from __future__ import annotations

import logging

from aiogram.types import BotCommand

from app.core.roles import Role
from app.core.speaker import Speaker

log = logging.getLogger(__name__)

# Trader receives every plain command in the group, so its menu lists all of them.
BOT_COMMANDS: dict[Role, list[tuple[str, str]]] = {
    Role.TRADER: [
        ("help", "Справка по всем ботам"),
        ("ping", "Проверка связи (отвечают все боты)"),
        ("connect", "Подключить paper-счёт Alpaca (в личке)"),
        ("status", "Счёт: equity и buying power"),
        ("disconnect", "Удалить ключи Alpaca"),
        ("report", "Отчёт: /report day|week|all"),
        ("reconcile", "Сверка позиций с Alpaca"),
        ("limits", "Риск-лимиты"),
        ("setlimit", "Изменить лимит: /setlimit на бумагу 30%"),
        ("value", "DCF-оценка: /value MSFT"),
        ("undo", "Отменить последнюю ручную сделку"),
        ("cancel", "Отменить текущий диалог"),
        ("demo_event", "Тестовое событие для ботов"),
    ],
    Role.RISK: [
        ("limits", "Риск-лимиты"),
        ("setlimit", "Изменить лимит: /setlimit на бумагу 30%"),
        ("ping", "Проверка связи"),
    ],
    Role.REPORTER: [
        ("report", "Отчёт: /report day|week|all"),
        ("reconcile", "Сверка позиций с Alpaca"),
        ("ping", "Проверка связи"),
    ],
    Role.ANALYST: [
        ("value", "DCF-оценка: /value MSFT"),
        ("ping", "Проверка связи"),
    ],
}


async def setup_commands(speaker: Speaker) -> None:
    for role, bot in speaker.bots.items():
        cmds = [BotCommand(command=c, description=d) for c, d in BOT_COMMANDS.get(role, [])]
        try:
            await bot.set_my_commands(cmds)
        except Exception as exc:
            log.warning("set_my_commands for %s failed: %r", role, exc)
