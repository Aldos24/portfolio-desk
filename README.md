# Portfolio Desk

Учебный проект по курсу «Финансовое моделирование» (KBTU). Автор: Aldiyar Berik.

Telegram-группа с четырьмя ботами-ролями, которые ведут **paper-портфель на Alpaca**:

| Бот | Роль |
|-----|------|
| 🧑‍💼 **Трейдер** | принимает фразы («купи 10 AAPL», «купил вчера 20 NVDA по 120»), проверяет заявку, подтверждение ✅/❌, отправляет ордер в Alpaca, сообщает об исполнении |
| 🛡 **Риск-менеджер** | лимиты (вес бумаги, вес сектора), блок/предупреждение до отправки ордера, VaR/CVaR, просадка, сводка после сделок |
| 📊 **Аналитик** | DCF-оценка по данным SEC EDGAR: целевая цена, апсайд, допущения с версиями, чувствительность |
| 🧾 **Репортёр** | отчёты (P&L, доходность vs SPY, Sharpe, график), ежедневная сводка, ежечасная сверка с Alpaca |

Только paper trading: live-endpoint Alpaca запрещён в коде на нескольких уровнях.

---

## Главный принцип

- **LLM — только интерфейс**: текст → намерение + параметры (JSON). LLM **никогда не считает цифры**.
- Вся финансовая математика — детерминированный Python в `app/services/`, покрыта тестами
  на ручных примерах (числа посчитаны в комментариях тестов).
- Система полностью работает **без LLM** (`PARSER_MODE=rules`, по умолчанию).
- Источник истины по позициям и кэшу — **Alpaca**. Локальный учёт (ledger) — зеркало исполнений
  бота плюс внешние сделки (`source=manual`); расхождения ловит сверка.

## Архитектура

```
 Telegram-группа ──► 4 экземпляра aiogram Bot (один процесс, один Dispatcher)
        │                      │  RoleMiddleware: какой бот получил апдейт
        │                      │  AuditMiddleware: каждое входящее → audit_log (ключи скрыты)
        ▼                      ▼
   Трейдер (privacy OFF) ── видит весь текст группы
        │  core/parser: rules (regex) → [LLM только если правила не поняли] → pydantic
        │  упоминания других ботов → events.MENTION
        ▼
   core/events.py — in-process pub/sub (боты Telegram не получают сообщения друг друга)
        │  ping_all · mention · order_filled · order_update · demo_event
        ▼
 ┌──────────────┬───────────────────┬──────────────────┬───────────────────┐
 │ services/    │ trading.py        │ risk.py          │ valuation.py      │ reports.py
 │              │ pre-trade, submit │ лимиты, VaR,     │ DCF, sanity,      │ P&L, TWR, Sharpe,
 │              │ fills, manual     │ сектора          │ чувствительность  │ график; reconciliation.py
 │              │ ledger.py — средняя цена, realized/unrealized P&L (Decimal)               │
 └──────┬───────┴─────────┬─────────┴────────┬─────────┴───────────────────┘
        ▼                 ▼                  ▼
  adapters/alpaca_client  adapters/edgar     adapters/fred        db/models.py (SQLite)
  paper-only: REST +      SEC: CIK, SIC,     DGS10 (rf),          users, orders, trades,
  trade_updates stream,   companyfacts,      fallback RF_FALLBACK positions, limits, prices,
  дневные бары IEX        кэш 24 ч, ≤8 rps                         valuations, audit_log
```

**Поток ордера**: фраза → парсер → проверки Alpaca (тикер торгуется, дробные акции, часы рынка,
котировка или последнее закрытие, buying power, наличие позиции при продаже) →
`risk.pre_trade_check` (симуляция портфеля после сделки; hard — блок, soft — предупреждение) →
подтверждение ✅/❌ (60 с, только автор, повторное нажатие не создаёт второй ордер) →
ордер с `client_order_id` (UUID), строка в `orders` → поток `trade_updates` →
`trades` + ledger + событие `order_filled` → Трейдер, Риск и Аналитик реагируют.

**Privacy mode**: в группе Risk/Analyst/Reporter не получают обычные команды и @-упоминания,
поэтому Трейдер (privacy off) принимает их и передаёт через шину событий; отвечает нужный бот.

## Установка

Нужен Python 3.11+ (проверено на 3.14, Windows 11).

```powershell
git clone https://github.com/Aldos24/portfolio-desk.git
cd portfolio-desk
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
notepad .env
```

## Ключи (`.env`)

`.env` не коммитится (`.gitignore`). Ключи Alpaca пользователей в `.env` **не** пишутся —
они вводятся в личке боту командой `/connect` и хранятся в БД зашифрованными.

| Переменная | Где взять | Обязательно |
|---|---|---|
| `BOT_TOKEN_TRADER/RISK/ANALYST/REPORTER` | @BotFather → `/newbot` ×4; у Трейдера `/setprivacy` → Disable | да |
| `ALLOWED_CHAT_ID` | добавить ботов в группу, написать сообщение, `https://api.telegram.org/bot<TOKEN>/getUpdates` → `chat.id` (отрицательный) | да |
| `FERNET_KEY` | `.venv\Scripts\python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"` | да |
| `SEC_USER_AGENT` | строка `Имя Фамилия email@example.com` (требование SEC, ключ не нужен) | да, для оценки и секторов |
| `FRED_API_KEY` | fredaccount.stlouisfed.org (бесплатно) | нет, иначе `RF_FALLBACK` |
| `RF_FALLBACK`, `ERP` | безрисковая ставка и премия за риск, доли (0.043, 0.045) | есть по умолчанию |
| `PARSER_MODE` | `rules` или `hybrid` (правила → LLM) | `rules` |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | любой OpenAI-совместимый endpoint (Groq, Gemini, OpenRouter, Ollama) | нет |
| `REPORT_TIME` | время ежедневной сводки, Asia/Almaty | `09:00` |
| `DB_URL` | SQLAlchemy URL | `sqlite:///desk.db` |

Paper-ключи Alpaca: alpaca.markets → Paper Trading → API Keys (Key ID начинается с `PK`).

## Запуск

```powershell
.venv\Scripts\python -m app.main
```

Тесты (без сети, Alpaca/SEC/FRED/LLM/Telegram замоканы):

```powershell
.venv\Scripts\pytest -q
```

Демо вне часов рынка — сид-данные и сценарий на 5 минут: [scripts/demo.md](scripts/demo.md).

```powershell
.venv\Scripts\python -m scripts.seed_demo --dry-run
```

## Команды и фразы

| Что | Пример |
|---|---|
| Проверка связи | `/ping`, `/help` |
| Подключение счёта (в личке) | `/connect`, `/status`, `/disconnect` |
| Ордер в Alpaca | `купи 10 AAPL`, `продай 5 MSFT по 410`, `buy $500 of SPY`, `sell 3 TSLA at market` |
| Внешняя сделка (без Alpaca) | `купил вчера 20 NVDA по 120 комиссия 1`, `/undo` — отменить последнюю |
| Лимиты | `/limits`, `лимит на бумагу 25%`, `жёсткий лимит на сектор 60%`, `/setlimit на бумагу 30%` |
| Риск-сводка | `@RiskManagerQAZBot отчёт` |
| Оценка | `оцени MSFT`, `/value MSFT`, `MSFT wacc 9%`, `MSFT g 2%`, `маржа MSFT 40%` |
| Отчёты | `/report day\|week\|all`, `отчёт за неделю`, `/reconcile` |

Если не хватает поля, бот задаёт уточняющий вопрос («Сколько AAPL купить?»).

## Модели

**Ledger** (`services/ledger.py`): метод средней цены. Покупка:
`avg = (q0·p0 + q·p + fees)/(q0+q)`; продажа: avg не меняется, `realized = (p − avg)·q − fees`;
шорты запрещены. Деньги — `Decimal`.

**Риск** (`services/risk.py`): веса от полной стоимости (позиции + кэш), сектор по SIC-коду SEC;
исторический VaR 95% 1д и CVaR по 250 дням для текущих позиций
(`k = ⌈n·5%⌉`, VaR = −k-я худшая доходность); максимальная просадка. Лимиты по умолчанию:
бумага 25% soft / 35% hard, сектор 50% soft. Проверяются только нарушения, которые сделка
создаёт или усиливает.

**Отчёты** (`services/reports.py`): доходность time-weighted (докупка — не доход),
Sharpe = `mean(r − rf/252)/std(r)·√252`, сравнение с SPY за те же даты.

**Данные для оценки** (`services/fundamentals.py`): companyfacts → 5 лет, только 10-K с `fp=FY`,
одно значение на год (самое позднее раскрытие), запасные XBRL-теги по каждому году,
поправка числа акций на сплиты; отказ для финансовых компаний (SIC 6000–6799) и не-US GAAP.
Бета: недельные доходности за 2 года vs SPY, OLS, Blume `0.67β + 0.33`.

**DCF** (`services/valuation.py`): рост от CAGR за 3 года линейно к g = 2.5% за 5 лет;
маржа, D&A, capex, NWC — средние доли за 3 года; налог — эффективная ставка в коридоре 10–30%;
WACC = CAPM + стоимость долга, веса по рыночной стоимости;
`FCFF = EBIT(1−t) + D&A − capex − ΔNWC`; TV по Гордону; `(EV − чистый долг)/акции`.
Предупреждения: g ≥ rf; WACC − g < 2 п.п.; TV > 75% EV; EV/EBITDA вне 3–40x.
Таблица чувствительности WACC ±1 п.п. × g ±0.5 п.п. Каждое изменение допущения — новая версия
в `valuations`.

## Структура

```
app/
  main.py              # 4 бота + планировщик (APScheduler) + потоки trade_updates
  config.py            # Settings из .env (pydantic-settings), paper-only зафиксирован
  db/models.py         # SQLAlchemy-модели, init_db()
  bots/                # trader.py (+ trader_orders.py) risk.py analyst.py reporter.py, commands.py
  core/                # speaker.py events.py crypto.py roles.py, parser/ (rules, llm, schemas, router)
  adapters/            # alpaca_client.py edgar.py fred.py
  services/            # ledger trading streams risk sectors reports reconciliation fundamentals valuation accounts
scripts/               # seed_demo.py, demo.md
tests/                 # 324 теста, fixtures/ — урезанные companyfacts
```

## Известные ограничения

**Торговля и учёт**
- Только paper-счёт Alpaca, один счёт на пользователя Telegram; только акции/ETF США,
  ордера market/limit с `time_in_force=DAY`; шорты, опционы, стоп-ордера не поддерживаются.
- Позиции, купленные мимо бота (в веб-интерфейсе Alpaca), автоматически не импортируются —
  сверка их показывает; внести можно фразой «купил …».
- Комиссии Alpaca считаются нулевыми; дивиденды, сплиты и корпоративные действия в ledger не
  учитываются.
- Ожидающие подтверждения (кнопки ✅/❌) и диалоги (FSM) хранятся в памяти — теряются при
  перезапуске; ордера, уже отправленные в Alpaca, при этом не теряются.

**Риск и отчёты**
- Цены — дневные закрытия фида IEX (бесплатный, неполный объём); внутри дня риск не
  пересчитывается. Когда котировки нет (рынок закрыт), оценка заявки — по последнему закрытию.
- VaR/CVaR и просадка считаются для **текущих** позиций на истории цен (без учёта прошлых
  ребалансировок); нормальность не предполагается, но 250 дней — короткая выборка для хвостов.
- Сектор — по SIC-коду SEC и словарю диапазонов: грубо (например, ETF → «Прочее / фонды»).
- Портфель = счёт Alpaca + внешние позиции; кэш внешних сделок не моделируется.
- Sharpe за день/неделю статистически ненадёжен (мало наблюдений); бенчмарк — только SPY.

**Оценка (DCF)**
- Упрощённая FCFF-модель: стоимость долга = rf + 1.5 п.п. (процентных расходов нет в данных),
  долг по балансовой стоимости, без поправки на SBC, аренду и миноритариев.
- Средние доли за 3 года экстраполируются на 5 лет: для компаний с аномальным capex
  (например, MSFT в 2024–2026) оценка получается консервативной.
- Качество зависит от XBRL-тегов: компании меняют теги и используют собственные
  (MSFT D&A — приближение `Depreciation + AmortizationOfIntangibleAssets`; у NVDA в последнем
  10-K пропал тег ценных бумаг — используется более узкий запасной, есть предупреждение).
- Банки, страховые, REIT и отчётность по IFRS (20-F) не оцениваются — с объяснением.

**Интерфейс**
- Парсер на правилах понимает ограниченный набор формулировок (golden-набор в тестах);
  свободный текст — только в режиме `hybrid` с LLM, и результат всё равно проходит валидацию.
- Бот не может написать в личку первым: ответы Риска/Аналитика/Репортёра в личке Трейдера
  пересылаются через Трейдера, пока пользователь не нажмёт Start у них.
- Один процесс, SQLite: рассчитано на учебную группу, не на нагрузку.
