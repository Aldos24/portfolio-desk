"""Reporter bot: portfolio reports with a chart, reconciliation results, daily summary.

Same privacy-mode pattern as Risk: plain /report and /reconcile in the group, and
phrases like «отчёт за неделю», reach Trader, which calls the helpers below; Reporter
speaks through the speaker.
"""
from __future__ import annotations

import asyncio
import logging
import re

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from app.bots._role_bot import subscribe_ping_all
from app.bots.common import ChatAllowed, IsRole, is_private
from app.core import events
from app.core.roles import Role
from app.core.speaker import Speaker
from app.services.reconciliation import ReconciliationService, mismatch_text
from app.services.reports import ReportService, render_chart, report_text

log = logging.getLogger(__name__)

ROLE = Role.REPORTER
REPLY = ("🧾 Я Репортёр. Умею:\n"
         "• /report [day|week|all] или «отчёт за неделю» — стоимость, P&L, доходность vs SPY, "
         "Sharpe, топ позиций и график\n"
         "• /reconcile — сверка позиций с Alpaca (и так делаю каждый час)\n"
         "Каждый день присылаю сводку в группу.")
NOT_READY = "🧾 Отчёты сейчас недоступны."


def period_from_text(text: str | None) -> str:
    t = (text or "").lower()
    if re.search(r"недел|week", t):
        return "week"
    if re.search(r"\ball\b|вс[её]\s*врем|весь|за вс[её]|с начала|всё|все", t):
        return "all"
    return "day"


async def send_report(speaker: Speaker, reports: ReportService | None, chat_id: int,
                      tg_id: int, period: str = "day") -> None:
    if reports is None:
        await speaker.say(ROLE, chat_id, NOT_READY)
        return
    try:
        rep = await asyncio.to_thread(reports.report, tg_id, period)
        png = await asyncio.to_thread(render_chart, rep)
    except Exception:
        log.exception("report failed for %s", tg_id)
        await speaker.say(ROLE, chat_id, "❌ Не удалось построить отчёт.")
        return
    await speaker.say(ROLE, chat_id, report_text(rep))
    if png:
        await speaker.send_photo(ROLE, chat_id, png, caption="📈 Стоимость портфеля vs SPY",
                                 filename=f"portfolio_{period}.png")


async def send_reconcile(speaker: Speaker, recon: ReconciliationService | None, chat_id: int,
                         tg_id: int) -> None:
    if recon is None:
        await speaker.say(ROLE, chat_id, NOT_READY)
        return
    try:
        items = await asyncio.to_thread(recon.check, tg_id)
    except Exception:
        log.exception("reconciliation failed for %s", tg_id)
        await speaker.say(ROLE, chat_id, "❌ Сверка не удалась: Alpaca недоступна.")
        return
    await speaker.say(ROLE, chat_id, mismatch_text(items) if items
                      else "✅ Сверка: позиции в Alpaca совпадают с учётом.")


def build_router(allowed_chat_id: int | None, bus: events.EventBus, speaker: Speaker,
                 reports: ReportService | None = None,
                 recon: ReconciliationService | None = None) -> Router:
    router = Router(name=ROLE.value)
    router.message.filter(IsRole(ROLE), ChatAllowed(allowed_chat_id))

    def addressed(message: Message, command: CommandObject) -> bool:
        return is_private(message) or command.mention is not None

    @router.message(Command("ping"))
    async def ping(message: Message, command: CommandObject) -> None:
        if addressed(message, command):
            from app.bots.trader import pong_text
            await message.answer(pong_text(ROLE))

    @router.message(Command("report"))
    async def report(message: Message, command: CommandObject) -> None:
        if addressed(message, command):
            await send_report(speaker, reports, message.chat.id, message.from_user.id,
                              period_from_text(command.args))

    @router.message(Command("reconcile", "reconcil", "sverka"))
    async def reconcile(message: Message, command: CommandObject) -> None:
        if addressed(message, command):
            await send_reconcile(speaker, recon, message.chat.id, message.from_user.id)

    @router.message(F.text, ~F.text.startswith("/"), F.chat.type == "private")
    async def private_text(message: Message) -> None:
        await handle_text(speaker, reports, recon, message.chat.id, message.from_user.id,
                          message.text)

    return router


async def handle_text(speaker, reports, recon, chat_id: int, tg_id: int, text: str) -> None:
    t = re.sub(r"@\w+", " ", text or "")
    if re.search(r"сверк|reconcil", t, re.IGNORECASE):
        await send_reconcile(speaker, recon, chat_id, tg_id)
    elif re.search(r"отч[её]т|report|сводк", t, re.IGNORECASE):
        await send_report(speaker, reports, chat_id, tg_id, period_from_text(t))
    else:
        await speaker.say(ROLE, chat_id, REPLY)


def register_subscriptions(bus: events.EventBus, speaker: Speaker,
                           reports: ReportService | None = None,
                           recon: ReconciliationService | None = None) -> None:
    subscribe_ping_all(ROLE, bus, speaker)

    async def on_mention(payload: events.Payload) -> None:
        if payload.get("role") == ROLE.value:
            await handle_text(speaker, reports, recon, payload["chat_id"], payload["tg_id"],
                              payload.get("text") or "")

    async def on_demo_event(payload: events.Payload) -> None:
        await speaker.say(
            ROLE, payload["chat_id"],
            f"🧾 Репортёр: записал demo_event от {payload.get('user_name')} в журнал (тест).",
        )

    on_mention.__qualname__ = "reporter.on_mention"
    bus.subscribe(events.MENTION, on_mention)
    bus.subscribe(events.DEMO_EVENT, on_demo_event)


# --- scheduled jobs (called by APScheduler from main) --------------------------------

async def daily_summary(speaker: Speaker, reports: ReportService, chat_id: int) -> None:
    for tg_id in await asyncio.to_thread(reports.active_users):
        await send_report(speaker, reports, chat_id, tg_id, "day")


async def hourly_reconciliation(speaker: Speaker, recon: ReconciliationService,
                                chat_id: int | None) -> None:
    for tg_id in await asyncio.to_thread(recon.users):
        try:
            items, changed = await asyncio.to_thread(recon.check_and_diff, tg_id)
        except Exception as exc:
            log.warning("hourly reconciliation for %s failed: %r", tg_id, exc)
            continue
        if items and changed and chat_id is not None:
            await speaker.say(ROLE, chat_id, mismatch_text(items))
