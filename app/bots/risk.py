"""Risk bot handlers. Real risk logic arrives in Phase 6."""
from __future__ import annotations

from aiogram import Router

from app.bots._role_bot import build_role_router, subscribe_ping_all
from app.core import events
from app.core.roles import Role
from app.core.speaker import Speaker

ROLE = Role.RISK


def build_router(allowed_chat_id: int | None, bus: events.EventBus, speaker: Speaker) -> Router:
    return build_role_router(
        ROLE, allowed_chat_id,
        "🛡 Я Риск-менеджер. Пока умею только /ping — лимиты и риск-сводка появятся позже.",
    )


def register_subscriptions(bus: events.EventBus, speaker: Speaker) -> None:
    subscribe_ping_all(ROLE, bus, speaker)

    async def on_demo_event(payload: events.Payload) -> None:
        await speaker.say(
            ROLE, payload["chat_id"],
            f"🛡 Риск-менеджер: получил demo_event от {payload.get('user_name')}. "
            "Проверка рисков — ок (тест).",
        )

    bus.subscribe(events.DEMO_EVENT, on_demo_event)
