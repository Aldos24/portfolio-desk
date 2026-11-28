"""Analyst bot handlers. DCF valuation arrives in Phase 9."""
from __future__ import annotations

from aiogram import Router

from app.bots._role_bot import build_role_router, subscribe_ping_all
from app.core import events
from app.core.roles import Role
from app.core.speaker import Speaker

ROLE = Role.ANALYST


def build_router(allowed_chat_id: int | None, bus: events.EventBus, speaker: Speaker) -> Router:
    return build_role_router(
        ROLE, allowed_chat_id,
        "📊 Я Аналитик. Пока умею только /ping — оценка компаний (DCF) появится позже.",
    )


def register_subscriptions(bus: events.EventBus, speaker: Speaker) -> None:
    subscribe_ping_all(ROLE, bus, speaker)
