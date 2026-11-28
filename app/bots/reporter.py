"""Reporter bot handlers. Reports arrive in Phase 7."""
from __future__ import annotations

from aiogram import Router

from app.bots._role_bot import build_role_router, subscribe_ping_all
from app.core import events
from app.core.roles import Role
from app.core.speaker import Speaker

ROLE = Role.REPORTER


def build_router(allowed_chat_id: int | None, bus: events.EventBus, speaker: Speaker) -> Router:
    return build_role_router(
        ROLE, allowed_chat_id,
        "🧾 Я Репортёр. Пока умею только /ping — отчёты по портфелю появятся позже.",
    )


def register_subscriptions(bus: events.EventBus, speaker: Speaker) -> None:
    subscribe_ping_all(ROLE, bus, speaker)

    async def on_demo_event(payload: events.Payload) -> None:
        await speaker.say(
            ROLE, payload["chat_id"],
            f"🧾 Репортёр: записал demo_event от {payload.get('user_name')} в журнал (тест).",
        )

    bus.subscribe(events.DEMO_EVENT, on_demo_event)
