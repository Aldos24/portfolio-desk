"""Trader bot: entry point for users. Privacy mode OFF, so it sees all group text."""
from __future__ import annotations

import asyncio
import logging
import re

from aiogram import Bot, F, Router
from aiogram.filters import Command, CommandObject, CommandStart, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import Message

from app.adapters.alpaca_client import (
    AccountSummary,
    AlpacaAuthError,
    AlpacaUnavailable,
    LiveTradingForbidden,
)
from app.bots.common import (
    ConnectFlow,
    ChatAllowed,
    IsRole,
    is_private,
    looks_like_secret,
    mentioned_usernames,
)
from app.core import events
from app.core.crypto import CryptoNotConfigured
from app.core.parser.router import UNKNOWN_HINT, ParserRouter, ParseResult, describe, validate
from app.core.roles import Role
from app.core.speaker import Speaker
from app.services.accounts import AccountService, KeysUnreadable, NotConnected
from app.bots.trader_orders import (
    CONFIRM_TIMEOUT_S,
    OrderFlow,
    register_callbacks,
    subscribe_fill_messages,
)

log = logging.getLogger(__name__)

ROLE = Role.TRADER

HELP_TEXT = """Команды Portfolio Desk

🧑‍💼 Трейдер (я):
/ping — проверить, что я на связи (в группе отвечают все боты)
/help — эта справка
/connect — подключить paper-счёт Alpaca (только в личке)
/status — подключён ли счёт, equity и buying power
/disconnect — удалить сохранённые ключи Alpaca
/demo_event — тестовое событие: на него отвечают Риск-менеджер и Репортёр
Обычный текст — фразы: «купи 10 AAPL», «продай 5 MSFT по 410», «купил вчера 20 NVDA по 120»,
«buy $500 of SPY», «оцени MSFT», «MSFT wacc 9%», «лимит на бумагу 25%», «отчёт за неделю»
/cancel — отменить уточнение или подключение
/undo — отменить последнюю ручную (внешнюю) сделку
«купил …» — это запись внешней сделки (не в Alpaca); «купи …» — реальный ордер в Alpaca

🛡 Риск-менеджер:
/ping — проверка связи
/limits — лимиты; /setlimit на бумагу 30% [жёсткий] — изменить (или фразой «лимит на бумагу 30%»)
@-упоминание + «отчёт» — риск-сводка: веса, сектора, VaR 95%, CVaR, просадка
Перед ордером проверяет лимиты (жёсткий — блок, мягкий — предупреждение)

📊 Аналитик:
/ping — проверка связи
«оцени MSFT» или /value MSFT — DCF: целевая цена, апсайд, допущения, чувствительность
«MSFT wacc 9%», «MSFT g 2%», «маржа MSFT 40%» — новая версия допущений и пересчёт

🧾 Репортёр:
/ping — проверка связи
/report [day|week|all] или «отчёт за неделю» — P&L, доходность vs SPY, Sharpe, топ, график
/reconcile — сверка позиций с Alpaca (автоматически каждый час)
Ежедневная сводка в группу по расписанию"""

NOT_CONFIGURED = ("⚠️ Подключение счёта сейчас недоступно: на сервере не настроено "
                  "шифрование ключей (FERNET_KEY). Сообщи администратору.")
KEY_LEAK_WARNING = ("⚠️ Похоже, ты отправил ключ Alpaca в открытый чат. Я попытался удалить "
                    "сообщение, но считай ключ скомпрометированным: перевыпусти его в "
                    "Alpaca (Paper Trading → API Keys → Regenerate) и подключи заново через "
                    "/connect в личке.")


def pong_text(role: Role) -> str:
    return f"🏓 pong — {role.title_ru} ({role.value}) на связи"


def money(v) -> str:
    return f"${v:,.2f}"


def account_text(s: AccountSummary) -> str:
    return (f"Статус счёта: {s.status}\n"
            f"Equity: {money(s.equity)}\n"
            f"Buying power: {money(s.buying_power)}\n"
            f"Cash: {money(s.cash)}")


async def _delete_quietly(message: Message) -> bool:
    try:
        await message.delete()
        return True
    except Exception as exc:
        log.warning("could not delete message %s in chat %s: %r",
                    message.message_id, message.chat.id, exc)
        return False


class ClarifyFlow(StatesGroup):
    waiting = State()  # data: text (original phrase), intent, partial, missing


NOT_EXECUTED = ("\nЭту команду я пока только распознаю — оценка компаний и допущения "
                "подключатся на следующих этапах.")
TRADING_OFF = "⚠️ Торговля сейчас недоступна: сервер не настроен (FERNET_KEY)."
NUMERIC_FIELDS = {"qty", "notional", "price", "limit_price", "fees", "value"}


def addressed_roles(message: Message, speaker: Speaker) -> list[Role]:
    """Other role bots this message is addressed to (@mention or reply to their message)."""
    mentioned = mentioned_usernames(message)
    out = [r for r, u in speaker.usernames.items()
           if r != ROLE and u and u.lower() in mentioned]
    reply = message.reply_to_message
    if reply and reply.from_user:
        for r, b in speaker.bots.items():
            if r != ROLE and b.id == reply.from_user.id and r not in out:
                out.append(r)
    return out


def _merge_answer(data: dict, answer: str) -> dict | None:
    """Bare number answering a numeric question -> fill that field directly."""
    field = (data.get("missing") or [None])[0]
    a = answer.strip()
    if field == "qty" and data.get("intent") == "place_order" and "$" in a:
        field = "notional"  # "$500" answers "how much?" with a dollar amount
    a = a.replace("$", "").strip()
    if field in NUMERIC_FIELDS and re.fullmatch(r"-?\d+(?:[.,]\d+)?%?", a):
        return {"intent": data["intent"], **data["partial"], field: a}
    return None


def build_router(allowed_chat_id: int | None, bus: events.EventBus,
                 speaker: Speaker, accounts: AccountService | None = None,
                 parser: ParserRouter | None = None, trading=None, streams=None,
                 confirm_timeout: float = CONFIRM_TIMEOUT_S, risk_service=None,
                 report_service=None, recon_service=None, valuation_service=None) -> Router:
    from app.bots import analyst as analyst_bot
    from app.bots import reporter as reporter_bot
    from app.bots import risk as risk_bot
    parser = parser or ParserRouter("rules")
    router = Router(name=ROLE.value)
    router.message.filter(IsRole(ROLE), ChatAllowed(allowed_chat_id))
    flow = OrderFlow(trading, speaker, confirm_timeout) if trading is not None else None
    if flow is not None:
        register_callbacks(router, flow, IsRole(ROLE))

    @router.message(CommandStart())
    async def start(message: Message) -> None:
        await message.answer("Привет! Я Трейдер Portfolio Desk.\n\n" + HELP_TEXT)

    @router.message(Command("help"))
    async def help_(message: Message) -> None:
        await message.answer(HELP_TEXT)

    @router.message(Command("ping"))
    async def ping(message: Message, command: CommandObject) -> None:
        await message.answer(pong_text(ROLE))
        # Plain /ping in the group = roll call. Bots with privacy mode on may not receive
        # a plain command, so the others answer through the event bus instead.
        if not is_private(message) and command.mention is None:
            await bus.publish(events.PING_ALL, {"chat_id": message.chat.id})

    @router.message(Command("demo_event"))
    async def demo_event(message: Message) -> None:
        user = message.from_user
        await message.answer("📣 Публикую тестовое событие demo_event…")
        n = await bus.publish(events.DEMO_EVENT, {
            "chat_id": message.chat.id,
            "user_id": user.id if user else None,
            "user_name": (user.full_name if user else None) or "пользователь",
        })
        if n == 0:
            await message.answer("На событие никто не подписан.")

    # --- onboarding: /connect, /cancel, /status, /disconnect --------------------

    @router.message(Command("connect"))
    async def connect(message: Message, state: FSMContext, bot: Bot) -> None:
        if not is_private(message):
            me = await bot.me()
            await message.answer(f"🔐 Ключи подключаются только в личке. "
                                 f"Напиши мне в личку: @{me.username} → /connect")
            return
        if accounts is None or not accounts.configured:
            await message.answer(NOT_CONFIGURED)
            return
        await state.set_state(ConnectFlow.key_id)
        already = await asyncio.to_thread(accounts.is_connected, message.from_user.id)
        note = "\nСчёт уже подключён — новые ключи заменят старые.\n" if already else ""
        await message.answer(
            "🔐 Подключение paper-счёта Alpaca." + note + "\n"
            "Шаг 1/2: пришли API Key ID paper-счёта (начинается с PK).\n"
            "Где взять: alpaca.markets → Paper Trading → API Keys.\n"
            "Каждое сообщение с ключом я сразу удаляю. /cancel — отмена."
        )

    # Plain /limits and /setlimit: Risk (privacy ON) may not receive them in the group,
    # so Trader handles them and Risk answers through the speaker.
    @router.message(Command("value"))
    async def value_cmd(message: Message, command: CommandObject) -> None:
        await analyst_bot.handle_text(speaker, valuation_service, parser, message.chat.id,
                                      message.from_user.id, f"оцени {command.args or ''}",
                                      getattr(parser, "llm", None))

    @router.message(Command("undo"))
    async def undo(message: Message) -> None:
        if flow is None:
            await message.answer(TRADING_OFF)
            return
        await flow.undo(message, bus)

    # Same for Reporter's /report and /reconcile.
    @router.message(Command("report"))
    async def report(message: Message, command: CommandObject) -> None:
        await reporter_bot.send_report(speaker, report_service, message.chat.id,
                                       message.from_user.id,
                                       reporter_bot.period_from_text(command.args))

    @router.message(Command("reconcile", "reconcil", "sverka"))
    async def reconcile(message: Message) -> None:
        await reporter_bot.send_reconcile(speaker, recon_service, message.chat.id,
                                          message.from_user.id)

    @router.message(Command("limits"))
    async def limits(message: Message) -> None:
        await speaker.say(Role.RISK, message.chat.id,
                          await risk_bot.limits_reply(risk_service, message.from_user.id))

    @router.message(Command("setlimit"))
    async def setlimit(message: Message, command: CommandObject) -> None:
        await speaker.say(Role.RISK, message.chat.id, await risk_bot.setlimit_reply(
            risk_service, parser, message.from_user.id, command.args))

    @router.message(Command("cancel"), StateFilter(ClarifyFlow))
    async def cancel_clarify(message: Message, state: FSMContext) -> None:
        await state.clear()
        await message.answer("Ок, отменил.")

    @router.message(Command("cancel"), StateFilter(ConnectFlow))
    async def cancel(message: Message, state: FSMContext) -> None:
        await state.clear()
        await message.answer("Подключение отменено, ничего не сохранено.")

    @router.message(ConnectFlow.key_id, F.text, ~F.text.startswith("/"))
    async def got_key_id(message: Message, state: FSMContext) -> None:
        key_id = message.text.strip()
        deleted = await _delete_quietly(message)
        if key_id.startswith("AK"):
            await state.clear()
            await message.answer("⛔ Это ключ live-счёта (начинается с AK). Бот работает только "
                                 "с paper trading — пришли paper-ключи (PK…) через /connect.")
            return
        await state.update_data(key_id=key_id)
        await state.set_state(ConnectFlow.secret)
        await message.answer(
            ("🗑 Сообщение с Key ID удалено.\n" if deleted
             else "⚠️ Не смог удалить сообщение — удали его сам.\n")
            + "Шаг 2/2: пришли Secret Key."
        )

    @router.message(ConnectFlow.secret, F.text, ~F.text.startswith("/"))
    async def got_secret(message: Message, state: FSMContext) -> None:
        secret = message.text.strip()
        deleted = await _delete_quietly(message)
        key_id = (await state.get_data()).get("key_id", "")
        await state.clear()  # keys leave the FSM storage right away
        prefix = "" if deleted else "⚠️ Не смог удалить сообщение с секретом — удали его сам.\n"
        await message.answer(prefix + "⏳ Проверяю ключи в Alpaca (paper)…")
        try:
            summary = await asyncio.to_thread(
                accounts.connect, message.from_user.id, key_id, secret)
        except LiveTradingForbidden:
            await message.answer("⛔ Live-счета запрещены. Нужны paper-ключи (PK…). "
                                 "Ничего не сохранено.")
            return
        except AlpacaAuthError:
            await message.answer("❌ Alpaca не приняла ключи. Проверь, что это ключи именно "
                                 "Paper Trading и что Key ID и Secret от одной пары. "
                                 "Ничего не сохранено — попробуй ещё раз: /connect")
            return
        except AlpacaUnavailable:
            await message.answer("❌ Alpaca сейчас недоступна, проверить ключи не получилось. "
                                 "Ничего не сохранено — попробуй позже: /connect")
            return
        except CryptoNotConfigured:
            await message.answer(NOT_CONFIGURED)
            return
        except Exception:
            log.exception("connect failed for user %s", message.from_user.id)
            await message.answer("❌ Не удалось подключить счёт из-за внутренней ошибки. "
                                 "Ничего не сохранено.")
            return
        await message.answer("✅ Paper-счёт Alpaca подключён, ключи сохранены в "
                             "зашифрованном виде.\n\n" + account_text(summary))
        if streams is not None:
            try:
                streams.start(message.from_user.id)
            except Exception:
                log.exception("can't start trade stream for %s", message.from_user.id)

    @router.message(ConnectFlow.key_id)
    @router.message(ConnectFlow.secret)
    async def connect_wrong_input(message: Message) -> None:
        await message.answer("Жду ключ текстом. /cancel — отменить подключение.")

    @router.message(Command("status"))
    async def status(message: Message) -> None:
        if accounts is None or not accounts.configured:
            await message.answer(NOT_CONFIGURED)
            return
        tg_id = message.from_user.id
        try:
            summary = await asyncio.to_thread(accounts.account_summary, tg_id)
        except KeysUnreadable:
            await message.answer("⚠️ Сохранённые ключи не читаются (сменился ключ шифрования). "
                                 "Подключи счёт заново: /connect в личке.")
            return
        except NotConnected:
            await message.answer("Счёт Alpaca не подключён. Подключи его: /connect в личке.")
            return
        except AlpacaAuthError:
            await message.answer("⚠️ Alpaca больше не принимает сохранённые ключи (возможно, "
                                 "их перевыпустили). Подключи заново: /connect в личке.")
            return
        except AlpacaUnavailable:
            await message.answer("❌ Alpaca сейчас недоступна. Попробуй позже.")
            return
        except Exception:
            log.exception("status failed for user %s", tg_id)
            await message.answer("❌ Не удалось получить данные счёта.")
            return
        await message.answer("✅ Alpaca paper подключён.\n" + account_text(summary))

    @router.message(Command("disconnect"))
    async def disconnect(message: Message) -> None:
        if accounts is None:
            await message.answer(NOT_CONFIGURED)
            return
        removed = await asyncio.to_thread(accounts.disconnect, message.from_user.id)
        if streams is not None:
            streams.stop(message.from_user.id)
        await message.answer("🗑 Ключи Alpaca удалены." if removed
                             else "Счёт и так не подключён — удалять нечего.")

    # --- plain text -> parser -----------------------------------------------------

    async def _reply_parsed(message: Message, state: FSMContext, res: ParseResult,
                            text: str, bot: Bot) -> None:
        if res.clarify is not None:
            await state.set_state(ClarifyFlow.waiting)
            await state.update_data(text=text, intent=res.clarify.intent,
                                    partial=res.clarify.partial, missing=res.clarify.missing)
            await message.answer("❓ " + res.clarify.question + "\n/cancel — отменить")
            return
        await state.clear()
        if res.ok:
            kind = res.intent.intent
            if kind in ("value_company", "set_assumption"):
                await analyst_bot.handle_intent(speaker, valuation_service, message.chat.id,
                                                message.from_user.id, res.intent,
                                                getattr(parser, "llm", None))
                return
            if kind == "report":
                await reporter_bot.send_report(speaker, report_service, message.chat.id,
                                               message.from_user.id, res.intent.period)
                return
            if kind == "set_limit":
                text = await risk_bot.apply_set_limit(risk_service, message.from_user.id,
                                                      res.intent)
                await speaker.say(Role.RISK, message.chat.id, text)
                return
            if kind in ("place_order", "record_trade"):
                if flow is None:
                    await message.answer(TRADING_OFF)
                elif kind == "place_order":
                    await flow.start(message, res.intent, bot)
                else:
                    await flow.record_manual(message, res.intent, bus)
                return
            src = " (через LLM)" if res.source == "llm" else ""
            await message.answer(f"Понял{src}: {describe(res.intent)}" + NOT_EXECUTED)
            return
        reason = res.intent.reason if res.intent is not None else ""
        if reason.startswith("Некорректные данные"):
            await message.answer("⚠️ " + reason)
        elif is_private(message):
            await message.answer(UNKNOWN_HINT)
        # unknown chatter in the group: stay silent

    @router.message(ClarifyFlow.waiting, F.text, ~F.text.startswith("/"))
    async def clarify_answer(message: Message, state: FSMContext, bot: Bot) -> None:
        data = await state.get_data()
        raw = _merge_answer(data, message.text)
        if raw is not None:
            res = validate(raw)
            combined = data.get("text", "")
        else:
            combined = f"{data.get('text', '')} {message.text}"
            res = await parser.aparse(combined)
        if res.intent is not None and not res.ok and not res.clarify:
            await state.clear()
            await message.answer("Не получилось разобрать ответ. Напиши фразу целиком, "
                                 "например «купи 10 AAPL». " + (res.intent.reason or ""))
            return
        await _reply_parsed(message, state, res, combined, bot)

    @router.message(F.text, ~F.text.startswith("/"))
    async def plain_text(message: Message, bot: Bot, state: FSMContext) -> None:
        if looks_like_secret(message.text):
            await _delete_quietly(message)
            if is_private(message):
                await message.answer("Похоже на ключ Alpaca. Я удалил сообщение. "
                                     "Чтобы подключить счёт, начни с /connect.")
            else:
                await message.answer(KEY_LEAK_WARNING)
            return
        # Text addressed to another role bot: with privacy mode ON Telegram doesn't deliver
        # plain @mentions to it, so Trader relays the text through the event bus.
        targets = addressed_roles(message, speaker)
        if targets:
            if not is_private(message):
                for role in targets:
                    await bus.publish(events.MENTION, {
                        "role": role.value, "chat_id": message.chat.id,
                        "tg_id": message.from_user.id, "text": message.text})
            return
        res = await parser.aparse(message.text)
        await _reply_parsed(message, state, res, message.text, bot)

    return router


def register_subscriptions(bus: events.EventBus, speaker: Speaker) -> None:
    """Trader reports fills / rejections coming from the trade_updates stream."""
    subscribe_fill_messages(bus, speaker)
