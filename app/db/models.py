"""SQLAlchemy 2.0 models and DB initialisation.

Money and quantities are stored as exact decimal strings (see DecimalStr): SQLite has no
native DECIMAL, and all financial math happens in Python with Decimal anyway.
Timestamps are stored in UTC.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.types import TypeDecorator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DecimalStr(TypeDecorator):
    """Decimal stored losslessly as TEXT."""

    impl = String(64)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if isinstance(value, float):
            raise TypeError("Use Decimal (or str/int), not float, for money/qty")
        return str(Decimal(value))

    def process_result_value(self, value, dialect):
        return None if value is None else Decimal(value)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    tg_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    alpaca_key_enc: Mapped[str | None] = mapped_column(Text)
    alpaca_secret_enc: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Order(Base):
    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint("side IN ('buy','sell')", name="ck_orders_side"),
        CheckConstraint("type IN ('market','limit')", name="ck_orders_type"),
        CheckConstraint("qty IS NOT NULL OR notional IS NOT NULL", name="ck_orders_size"),
        Index("ix_orders_tg_id", "tg_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tg_id: Mapped[int] = mapped_column(BigInteger)
    client_order_id: Mapped[str] = mapped_column(String(64), unique=True)
    symbol: Mapped[str] = mapped_column(String(16))
    side: Mapped[str] = mapped_column(String(4))
    qty: Mapped[Decimal | None] = mapped_column(DecimalStr)
    notional: Mapped[Decimal | None] = mapped_column(DecimalStr)
    type: Mapped[str] = mapped_column(String(8), default="market")
    limit_price: Mapped[Decimal | None] = mapped_column(DecimalStr)
    status: Mapped[str] = mapped_column(String(24), default="new")
    raw_text: Mapped[str | None] = mapped_column(Text)
    parsed_json: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Trade(Base):
    __tablename__ = "trades"
    __table_args__ = (
        CheckConstraint("side IN ('buy','sell')", name="ck_trades_side"),
        CheckConstraint("source IN ('alpaca','manual')", name="ck_trades_source"),
        Index("ix_trades_tg_symbol", "tg_id", "symbol"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[int | None] = mapped_column(ForeignKey("orders.id"), nullable=True)
    tg_id: Mapped[int] = mapped_column(BigInteger)
    symbol: Mapped[str] = mapped_column(String(16))
    side: Mapped[str] = mapped_column(String(4))
    qty: Mapped[Decimal] = mapped_column(DecimalStr)
    price: Mapped[Decimal] = mapped_column(DecimalStr)
    fees: Mapped[Decimal] = mapped_column(DecimalStr, default=Decimal("0"))
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    source: Mapped[str] = mapped_column(String(8))


class Position(Base):
    __tablename__ = "positions"

    tg_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    symbol: Mapped[str] = mapped_column(String(16), primary_key=True)
    qty: Mapped[Decimal] = mapped_column(DecimalStr)
    avg_cost: Mapped[Decimal] = mapped_column(DecimalStr)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class Limit(Base):
    __tablename__ = "limits"
    __table_args__ = (Index("ix_limits_tg_id", "tg_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # NULL tg_id = system-wide default limit
    tg_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    type: Mapped[str] = mapped_column(String(32))
    value: Mapped[Decimal] = mapped_column(DecimalStr)
    hard: Mapped[bool] = mapped_column(Boolean, default=False)


class Price(Base):
    __tablename__ = "prices"

    symbol: Mapped[str] = mapped_column(String(16), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    close: Mapped[Decimal] = mapped_column(DecimalStr)


class Valuation(Base):
    __tablename__ = "valuations"
    __table_args__ = (
        UniqueConstraint("tg_id", "symbol", "version", name="uq_valuations_version"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tg_id: Mapped[int] = mapped_column(BigInteger)
    symbol: Mapped[str] = mapped_column(String(16))
    version: Mapped[int] = mapped_column(Integer)
    assumptions_json: Mapped[str] = mapped_column(Text)
    result_json: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AuditLog(Base):
    __tablename__ = "audit_log"
    __table_args__ = (Index("ix_audit_log_ts", "ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tg_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    event: Mapped[str] = mapped_column(String(64))
    payload_json: Mapped[str | None] = mapped_column(Text)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


def make_engine(db_url: str | None = None) -> Engine:
    if db_url is None:
        from app.config import get_settings

        db_url = get_settings().db_url
    kwargs: dict = {}
    if db_url.startswith("sqlite"):
        # Handlers touch the DB from asyncio.to_thread workers.
        kwargs["connect_args"] = {"check_same_thread": False}
        if db_url in ("sqlite://", "sqlite:///:memory:"):
            from sqlalchemy.pool import StaticPool
            kwargs["poolclass"] = StaticPool  # one shared in-memory DB for all threads
    return create_engine(db_url, future=True, **kwargs)


def init_db(db_url: str | None = None) -> Engine:
    """Create all tables (idempotent) and return the engine."""
    engine = make_engine(db_url)
    Base.metadata.create_all(engine)
    return engine


def make_session_factory(engine: Engine) -> sessionmaker:
    return sessionmaker(bind=engine, expire_on_commit=False)
