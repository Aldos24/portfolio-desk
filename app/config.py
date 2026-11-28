"""Application settings loaded from environment / .env.

Secrets are only accessed through this module. Never log Settings as a whole.
"""
from __future__ import annotations

import re
from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Telegram
    bot_token_trader: SecretStr | None = None
    bot_token_risk: SecretStr | None = None
    bot_token_analyst: SecretStr | None = None
    bot_token_reporter: SecretStr | None = None
    allowed_chat_id: int | None = None

    # Crypto
    fernet_key: SecretStr | None = None

    # Data sources
    sec_user_agent: str | None = None
    fred_api_key: SecretStr | None = None
    rf_fallback: Decimal = Decimal("0.043")
    erp: Decimal = Decimal("0.045")

    # Parser / LLM
    parser_mode: Literal["rules", "hybrid"] = "rules"
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None

    # Schedule
    report_time: str = "09:00"
    timezone: str = "Asia/Almaty"

    # DB
    db_url: str = "sqlite:///desk.db"

    # Logging
    log_level: str = "INFO"
    log_dir: str = "logs"

    # Hard-coded safety: paper trading only. Not configurable from env.
    alpaca_paper: bool = Field(default=True, frozen=True, exclude=True)

    @field_validator(
        "allowed_chat_id",
        "sec_user_agent",
        "llm_base_url",
        "llm_model",
        "bot_token_trader",
        "bot_token_risk",
        "bot_token_analyst",
        "bot_token_reporter",
        "fernet_key",
        "fred_api_key",
        "llm_api_key",
        mode="before",
    )
    @classmethod
    def _empty_to_none(cls, v):
        # .env.example ships empty values; treat "" as "not set".
        if isinstance(v, str) and v.strip() == "":
            return None
        return v

    @field_validator("report_time")
    @classmethod
    def _check_report_time(cls, v: str) -> str:
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", v):
            raise ValueError("REPORT_TIME must be HH:MM (24h)")
        return v

    @field_validator("alpaca_paper")
    @classmethod
    def _paper_only(cls, v: bool) -> bool:
        if v is not True:
            raise ValueError("Only Alpaca paper trading is allowed")
        return v

    @property
    def llm_enabled(self) -> bool:
        return (
            self.parser_mode == "hybrid"
            and bool(self.llm_base_url)
            and bool(self.llm_model)
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
