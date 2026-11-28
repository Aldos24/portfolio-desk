"""Trader bot: entry point for users. Privacy mode OFF, so it sees all group text."""
from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, F, Router
from aiogram.filters import Command, CommandObject, CommandStart, StateFilter
from aiogram.fsm.context import FSMContext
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
from app.core.roles import Role
from app.core.speaker import Speaker
from app.services.accounts import AccountService, KeysUnreadable, NotConnected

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
Обычный текст — торговые фразы («купи 10 AAPL») научусь разбирать позже

🛡 Риск-менеджер:
/ping — проверка связи
Упоминание @-ником — пока просто отвечает, риск-сводка появится позже

📊 Аналитик:
/ping — проверка связи
Упоминание @-ником — оценка компаний (DCF) появится позже

🧾 Репортёр:
/ping — проверка связи
Упоминание @-ником — отчёты появятся позже"""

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


def build_router(allowed_chat_id: int | None, bus: events.EventBus,
                 speaker: Speaker, accounts: AccountService | None = None) -> Router:
    router = Router(name=ROLE.value)
    router.message.filter(IsRole(ROLE), ChatAllowed(allowed_chat_id))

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
        await message.answer("🗑 Ключи Alpaca удалены." if removed
                             else "Счёт и так не подключён — удалять нечего.")

    # --- plain text --------------------------------------------------------------

    @router.message(F.text, ~F.text.startswith("/"))
    async def plain_text(message: Message, bot: Bot) -> None:
        if looks_like_secret(message.text):
            await _delete_quietly(message)
            if is_private(message):
                await message.answer("Похоже на ключ Alpaca. Я удалил сообщение. "
                                     "Чтобы подключить счёт, начни с /connect.")
            else:
                await message.answer(KEY_LEAK_WARNING)
            return
        # Text addressed to another role bot is that bot's business.
        if mentioned_usernames(message) & speaker.other_usernames(ROLE):
            return
        await message.answer(
            "Принял сообщение. Разбирать торговые фразы я научусь позже — "
            "пока смотри /help."
        )

    return router


def register_subscriptions(bus: events.EventBus, speaker: Speaker) -> None:
    """Trader has no subscriptions yet (order_filled comes in Phase 5)."""
