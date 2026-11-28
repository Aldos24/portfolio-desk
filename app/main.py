"""Entry point: `python -m app.main`.

One process, one Dispatcher, 4 Bot instances (Trader, Risk, Analyst, Reporter).
Scheduler and Alpaca stream are added in later phases.
"""
from __future__ import annotations

import asyncio
import logging

from aiogram import Bot

from app.bots.commands import setup_commands
from app.bots.dispatcher import build_dispatcher
from app.config import Settings, get_settings
from app.core.crypto import Crypto, CryptoNotConfigured
from app.core.events import bus
from app.core.parser.router import ParserRouter
from app.core.roles import Role
from app.core.speaker import speaker
from app.db.models import init_db, make_session_factory
from app.logging_config import setup_logging
from app.services.accounts import AccountService
from app.adapters.edgar import SecClient
from app.adapters.fred import FredClient, risk_free_rate
from app.services.reconciliation import ReconciliationService
from app.services.fundamentals import ValuationDataService
from app.services.reports import ReportService
from app.services.valuation import ValuationService
from app.services.risk import RiskService, make_sector_lookup
from app.services.streams import TradeStreamManager
from app.services.trading import TradingService

log = logging.getLogger(__name__)


def make_bots(settings: Settings) -> dict[Role, Bot]:
    missing = [f"BOT_TOKEN_{r.name}" for r in Role
               if getattr(settings, f"bot_token_{r.value}") is None]
    if missing:
        raise SystemExit("Не заданы токены в .env: " + ", ".join(missing))
    return {r: Bot(token=getattr(settings, f"bot_token_{r.value}").get_secret_value())
            for r in Role}


async def run(settings: Settings) -> None:
    engine = init_db(settings.db_url)
    session_factory = make_session_factory(engine)

    if settings.allowed_chat_id is None:
        log.warning("ALLOWED_CHAT_ID is not set: bots will answer in private chats only")

    try:
        crypto = Crypto.from_settings(settings)
    except CryptoNotConfigured as exc:
        log.warning("%s: /connect and /status are disabled until FERNET_KEY is set", exc)
        crypto = None
    accounts = AccountService(session_factory, crypto)

    bots = make_bots(settings)
    for role, b in bots.items():
        speaker.register(role, b)

    try:
        names = await speaker.load_identities()
    except Exception as exc:
        for b in bots.values():
            await b.session.close()
        raise SystemExit(f"Не удалось подключиться к Telegram (getMe): {exc!r}") from exc
    for role, name in names.items():
        log.info("%s bot: @%s", role, name)
    await setup_commands(speaker)

    if not settings.sec_user_agent:
        log.warning("SEC_USER_AGENT is not set: sector concentration will show 'Прочее'")
    sec_client = SecClient(settings.sec_user_agent)
    sector_lookup = make_sector_lookup(sec_client)
    risk_service = RiskService(session_factory,
                               accounts.get_broker if accounts.configured else None,
                               sector_lookup)

    trading = streams = None
    if accounts.configured:
        trading = TradingService(session_factory, accounts.get_broker, bus,
                                 risk_service=risk_service)
        streams = TradeStreamManager(accounts, trading.handle_trade_update)

    fred = FredClient(settings.fred_api_key.get_secret_value() if settings.fred_api_key else None)
    report_service = ReportService(session_factory, risk_service,
                                   lambda: risk_free_rate(fred, settings.rf_fallback))
    recon_service = ReconciliationService(
        session_factory, accounts.get_broker if accounts.configured else None)

    valuation_service = ValuationService(
        session_factory,
        ValuationDataService(sec_client, risk_service,
                             lambda: risk_free_rate(fred, settings.rf_fallback)),
        erp=settings.erp)

    dp = build_dispatcher(allowed_chat_id=settings.allowed_chat_id,
                          session_factory=session_factory, bus=bus, speaker=speaker,
                          accounts=accounts, parser=ParserRouter.from_settings(settings),
                          trading=trading, streams=streams, risk_service=risk_service,
                          report_service=report_service, recon_service=recon_service,
                          valuation_service=valuation_service)
    if streams is not None:
        log.info("trade_updates streams started for %d connected user(s)", streams.start_all())
    scheduler = make_scheduler(settings, report_service, recon_service)
    scheduler.start()
    log.info("Starting polling for %d bots", len(bots))
    try:
        await dp.start_polling(*bots.values())
    finally:
        scheduler.shutdown(wait=False)
        if streams is not None:
            streams.stop_all()
        engine.dispose()


def make_scheduler(settings: Settings, report_service, recon_service):
    """Daily summary at REPORT_TIME (Asia/Almaty) + hourly reconciliation."""
    from zoneinfo import ZoneInfo

    from apscheduler.schedulers.asyncio import AsyncIOScheduler
    from apscheduler.triggers.cron import CronTrigger
    from apscheduler.triggers.interval import IntervalTrigger

    from app.bots.reporter import daily_summary, hourly_reconciliation

    tz = ZoneInfo(settings.timezone)
    scheduler = AsyncIOScheduler(timezone=tz)
    hour, minute = map(int, settings.report_time.split(":"))
    if settings.allowed_chat_id is not None:
        scheduler.add_job(daily_summary, CronTrigger(hour=hour, minute=minute, timezone=tz),
                          args=[speaker, report_service, settings.allowed_chat_id],
                          id="daily_summary", misfire_grace_time=3600, coalesce=True)
    else:
        log.warning("ALLOWED_CHAT_ID is not set: daily summary is disabled")
    scheduler.add_job(hourly_reconciliation, IntervalTrigger(hours=1, timezone=tz),
                      args=[speaker, recon_service, settings.allowed_chat_id],
                      id="reconciliation", misfire_grace_time=600, coalesce=True)
    log.info("scheduler: daily summary at %s %s, reconciliation every hour",
             settings.report_time, settings.timezone)
    return scheduler


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        log.info("Stopped by user")


if __name__ == "__main__":
    main()
