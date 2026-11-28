"""Entry point: `python -m app.main`.

One process, one Dispatcher, 4 Bot instances (Trader, Risk, Analyst, Reporter).
Scheduler and Alpaca stream are added in later phases.
"""
from __future__ import annotations

import asyncio
import logging

from aiogram import Bot

from app.bots.dispatcher import build_dispatcher
from app.config import Settings, get_settings
from app.core.crypto import Crypto, CryptoNotConfigured
from app.core.events import bus
from app.core.roles import Role
from app.core.speaker import speaker
from app.db.models import init_db, make_session_factory
from app.logging_config import setup_logging
from app.services.accounts import AccountService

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

    dp = build_dispatcher(allowed_chat_id=settings.allowed_chat_id,
                          session_factory=session_factory, bus=bus, speaker=speaker,
                          accounts=accounts)
    log.info("Starting polling for %d bots", len(bots))
    try:
        await dp.start_polling(*bots.values())
    finally:
        engine.dispose()


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        log.info("Stopped by user")


if __name__ == "__main__":
    main()
