"""Builds the single Dispatcher that serves all 4 role bots."""
from __future__ import annotations

from aiogram import Dispatcher

from app.bots import analyst, reporter, risk, trader
from app.bots.common import AuditMiddleware, RoleMiddleware
from app.core.events import EventBus
from app.core.speaker import Speaker
from app.services.accounts import AccountService

PASSIVE_ROLE_MODULES = (risk, analyst, reporter)


def build_dispatcher(*, allowed_chat_id: int | None, session_factory,
                     bus: EventBus, speaker: Speaker,
                     accounts: AccountService | None = None) -> Dispatcher:
    # Default MemoryStorage: FSM data (incl. a Key ID mid-/connect) lives only in RAM.
    dp = Dispatcher()
    dp.update.outer_middleware(RoleMiddleware(speaker))
    dp.message.outer_middleware(AuditMiddleware(session_factory, allowed_chat_id))

    dp.include_router(trader.build_router(allowed_chat_id, bus, speaker, accounts))
    trader.register_subscriptions(bus, speaker)
    for module in PASSIVE_ROLE_MODULES:
        dp.include_router(module.build_router(allowed_chat_id, bus, speaker))
        module.register_subscriptions(bus, speaker)
    return dp
