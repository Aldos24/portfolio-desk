"""Builds the single Dispatcher that serves all 4 role bots."""
from __future__ import annotations

from aiogram import Dispatcher

from app.bots import analyst, reporter, risk, trader
from app.bots.common import AuditMiddleware, RoleMiddleware
from app.core.events import EventBus
from app.core.parser.router import ParserRouter
from app.core.speaker import Speaker
from app.services.accounts import AccountService

PASSIVE_ROLE_MODULES = ()


def build_dispatcher(*, allowed_chat_id: int | None, session_factory,
                     bus: EventBus, speaker: Speaker,
                     accounts: AccountService | None = None,
                     parser: ParserRouter | None = None, trading=None, streams=None,
                     risk_service=None, report_service=None, recon_service=None,
                     valuation_service=None,
                     confirm_timeout: float | None = None) -> Dispatcher:
    # Default MemoryStorage: FSM data (incl. a Key ID mid-/connect) lives only in RAM.
    parser = parser or ParserRouter("rules")
    dp = Dispatcher()
    dp.update.outer_middleware(RoleMiddleware(speaker))
    dp.message.outer_middleware(AuditMiddleware(session_factory, allowed_chat_id))

    dp.include_router(trader.build_router(
        allowed_chat_id, bus, speaker, accounts, parser, trading, streams,
        risk_service=risk_service, report_service=report_service, recon_service=recon_service,
        valuation_service=valuation_service,
        **({} if confirm_timeout is None else {"confirm_timeout": confirm_timeout})))
    trader.register_subscriptions(bus, speaker)

    dp.include_router(risk.build_router(allowed_chat_id, bus, speaker, risk_service, parser))
    risk.register_subscriptions(bus, speaker, risk_service)

    dp.include_router(reporter.build_router(allowed_chat_id, bus, speaker,
                                            report_service, recon_service))
    reporter.register_subscriptions(bus, speaker, report_service, recon_service)

    llm = getattr(parser, "llm", None)
    dp.include_router(analyst.build_router(allowed_chat_id, bus, speaker, valuation_service,
                                           parser, llm))
    analyst.register_subscriptions(bus, speaker, valuation_service, parser, llm)

    for module in PASSIVE_ROLE_MODULES:
        dp.include_router(module.build_router(allowed_chat_id, bus, speaker))
        module.register_subscriptions(bus, speaker)
    return dp
