"""Bot roles."""
from __future__ import annotations

from enum import StrEnum


class Role(StrEnum):
    TRADER = "trader"
    RISK = "risk"
    ANALYST = "analyst"
    REPORTER = "reporter"

    @property
    def title_ru(self) -> str:
        return _TITLES_RU[self]


_TITLES_RU = {
    Role.TRADER: "Трейдер",
    Role.RISK: "Риск-менеджер",
    Role.ANALYST: "Аналитик",
    Role.REPORTER: "Репортёр",
}
