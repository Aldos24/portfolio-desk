"""SIC code -> sector (GICS-like, in Russian).

Specific ranges are checked first, then the broad SEC divisions.
"""
from __future__ import annotations

UNKNOWN = "Прочее / фонды"

# (from, to, sector) inclusive; first match wins
SIC_RANGES: list[tuple[int, int, str]] = [
    # --- specific overrides inside broad divisions
    (1300, 1399, "Энергетика"),            # oil & gas extraction
    (2900, 2999, "Энергетика"),            # petroleum refining
    (2830, 2836, "Здравоохранение"),       # pharma, biotech
    (3841, 3851, "Здравоохранение"),       # medical instruments
    (8000, 8099, "Здравоохранение"),       # health services
    (3570, 3579, "Технологии"),            # computers & office equipment
    (3600, 3699, "Технологии"),            # electronics, semiconductors (3674)
    (3810, 3829, "Технологии"),            # instruments
    (7370, 7379, "Технологии"),            # software & IT services
    (3711, 3716, "Потребительский (цикл.)"),  # motor vehicles
    (4800, 4899, "Коммуникации"),          # telecom, broadcasting
    (7810, 7819, "Коммуникации"),          # motion pictures
    (2700, 2799, "Коммуникации"),          # publishing
    (4900, 4999, "Коммунальные услуги"),
    (6798, 6798, "Недвижимость"),          # REITs
    (6500, 6599, "Недвижимость"),
    (6000, 6799, "Финансы"),
    (2000, 2199, "Потребительский (базовый)"),  # food, tobacco
    (5400, 5499, "Потребительский (базовый)"),  # food stores
    (5200, 5999, "Потребительский (цикл.)"),    # retail
    (7000, 7299, "Потребительский (цикл.)"),    # hotels, personal services
    # --- broad divisions
    (100, 999, "Сырьё"),
    (1000, 1499, "Сырьё"),
    (1500, 1799, "Промышленность"),
    (2000, 3999, "Промышленность"),
    (4000, 4799, "Промышленность"),        # transportation
    (5000, 5199, "Промышленность"),        # wholesale
    (7300, 8999, "Услуги"),
]


def sector_for_sic(sic: int | None) -> str:
    if sic is None:
        return UNKNOWN
    for lo, hi, name in SIC_RANGES:
        if lo <= sic <= hi:
            return name
    return UNKNOWN
