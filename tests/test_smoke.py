"""Phase 0 smoke tests: imports, config, logging, DB schema. No network, no real .env."""
from __future__ import annotations

import importlib
import logging
from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError

from app.config import Settings
from app.db.models import (
    AuditLog,
    Limit,
    Order,
    Position,
    Price,
    Trade,
    User,
    Valuation,
    init_db,
    make_session_factory,
)
from app.logging_config import setup_logging

MODULES = [
    "app.main",
    "app.bots.trader", "app.bots.risk", "app.bots.analyst", "app.bots.reporter",
    "app.core.speaker", "app.core.events", "app.core.crypto",
    "app.core.parser.rules", "app.core.parser.llm",
    "app.core.parser.schemas", "app.core.parser.router",
    "app.adapters.alpaca_client", "app.adapters.edgar", "app.adapters.fred",
    "app.services.ledger", "app.services.risk", "app.services.valuation",
    "app.services.reports", "app.services.reconciliation",
    "app.services.trading", "app.services.streams", "app.services.fundamentals",
    "app.services.sectors", "app.bots.commands", "app.bots.trader_orders", "scripts.seed_demo",
]


@pytest.mark.parametrize("name", MODULES)
def test_modules_import(name):
    importlib.import_module(name)


def test_settings_defaults_without_env():
    s = Settings(_env_file=None)
    assert s.parser_mode == "rules"
    assert s.rf_fallback == Decimal("0.043")
    assert s.erp == Decimal("0.045")
    assert s.report_time == "09:00"
    assert s.alpaca_paper is True
    assert s.llm_enabled is False


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("BOT_TOKEN_TRADER", "123:fake-token")
    monkeypatch.setenv("ALLOWED_CHAT_ID", "-1001234567890")
    monkeypatch.setenv("FRED_API_KEY", "")  # empty -> None
    monkeypatch.setenv("PARSER_MODE", "hybrid")
    s = Settings(_env_file=None)
    assert s.bot_token_trader.get_secret_value() == "123:fake-token"
    assert "fake-token" not in repr(s)  # secrets are masked
    assert s.allowed_chat_id == -1001234567890
    assert s.fred_api_key is None
    assert s.parser_mode == "hybrid"


def test_settings_reject_bad_values(monkeypatch):
    monkeypatch.setenv("PARSER_MODE", "magic")
    with pytest.raises(ValueError):
        Settings(_env_file=None)
    monkeypatch.setenv("PARSER_MODE", "rules")
    monkeypatch.setenv("REPORT_TIME", "25:00")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_paper_only_cannot_be_disabled(monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER", "false")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_logging_writes_file(tmp_path):
    path = setup_logging("INFO", tmp_path)
    setup_logging("INFO", tmp_path)  # idempotent
    logging.getLogger("smoke").info("hello log")
    for h in logging.getLogger().handlers:
        h.flush()
    assert path.read_text(encoding="utf-8").count("hello log") == 1


EXPECTED_TABLES = {
    "users", "orders", "trades", "positions",
    "limits", "prices", "valuations", "audit_log",
}


def test_init_db_creates_file_and_tables(tmp_path):
    db_file = tmp_path / "desk.db"
    engine = init_db(f"sqlite:///{db_file.as_posix()}")
    assert db_file.exists()
    assert set(inspect(engine).get_table_names()) == EXPECTED_TABLES
    init_db(f"sqlite:///{db_file.as_posix()}")  # idempotent
    engine.dispose()


@pytest.fixture
def session():
    engine = init_db("sqlite://")
    Session = make_session_factory(engine)
    with Session() as s:
        yield s
    engine.dispose()


def test_roundtrip_all_models(session):
    session.add(User(tg_id=42, alpaca_key_enc="enc-k", alpaca_secret_enc="enc-s"))
    order = Order(tg_id=42, client_order_id="uuid-1", symbol="AAPL", side="buy",
                  qty=Decimal("10"), type="market", status="submitted")
    session.add(order)
    session.flush()
    session.add_all([
        Trade(order_id=order.id, tg_id=42, symbol="AAPL", side="buy",
              qty=Decimal("10"), price=Decimal("190.12"), fees=Decimal("0"), source="alpaca"),
        Trade(tg_id=42, symbol="NVDA", side="buy", qty=Decimal("20"),
              price=Decimal("120"), fees=Decimal("1"), source="manual"),
        Position(tg_id=42, symbol="AAPL", qty=Decimal("10"), avg_cost=Decimal("190.12")),
        Limit(tg_id=None, type="position_weight", value=Decimal("0.25"), hard=False),
        Price(symbol="AAPL", date=date(2026, 11, 27), close=Decimal("190.12")),
        Valuation(tg_id=42, symbol="MSFT", version=1, assumptions_json="{}"),
        AuditLog(tg_id=42, event="message", payload_json='{"text": "hi"}'),
    ])
    session.commit()

    pos = session.get(Position, (42, "AAPL"))
    assert pos.avg_cost == Decimal("190.12")  # exact decimal, not float
    assert isinstance(pos.qty, Decimal)
    manual = session.scalars(select(Trade).where(Trade.source == "manual")).one()
    assert manual.order_id is None


def test_constraints(session):
    session.add(Order(tg_id=1, client_order_id="dup", symbol="SPY", side="buy",
                      notional=Decimal("500")))
    session.commit()
    session.add(Order(tg_id=1, client_order_id="dup", symbol="SPY", side="buy",
                      qty=Decimal("1")))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    session.add(Trade(tg_id=1, symbol="SPY", side="buy", qty=Decimal("1"),
                      price=Decimal("1"), source="robinhood"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_float_money_rejected(session):
    session.add(Price(symbol="X", date=date(2026, 1, 2), close=1.1))
    with pytest.raises(Exception):
        session.commit()
