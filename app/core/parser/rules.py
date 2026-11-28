"""Regex intent parser for Russian and English phrases.

Returns a *raw* dict: {"intent": ..., <fields as the user wrote them>}. It only extracts
text fragments; turning "9%" into 0.09 or "вчера" into a date is done by the pydantic
schemas, and missing fields are turned into questions by the router.
"""
from __future__ import annotations

import re
from typing import Any

NUM = r"\d+(?:[.,]\d+)?"

_FLAGS = re.IGNORECASE | re.UNICODE

# --- verbs -------------------------------------------------------------------
PAST_BUY = re.compile(r"\b(купил|купила|купили|приобрел\w*|bought)\b", _FLAGS)
PAST_SELL = re.compile(r"\b(продал|продала|продали|sold)\b", _FLAGS)
BUY = re.compile(r"\b(купи|купить|покупай|покупаю|докупи|buy)\b", _FLAGS)
SELL = re.compile(r"\b(продай|продать|продаю|продавай|sell)\b", _FLAGS)

REPORT = re.compile(r"\b(отчет\w*|report)\b", _FLAGS)
VALUE = re.compile(
    r"\b(оцени\w*|оценк\w*|valu\w*|dcf|fair\s+value|справедлив\w*\s+(?:цен\w*|стоимост\w*))\b",
    _FLAGS,
)
LIMIT_WORD = re.compile(r"\b(лимит\w*|limit\w*)\b", _FLAGS)
LIMIT_POSITION = re.compile(r"(бумаг\w*|позици\w*|акци\w*|тикер\w*|position|stock|ticker)", _FLAGS)
LIMIT_SECTOR = re.compile(r"(сектор\w*|отрасл\w*|sector)", _FLAGS)
HARD = re.compile(r"(жестк\w*|строг\w*|\bhard\b)", _FLAGS)

# assumption key -> regex (order matters: specific before generic)
ASSUMPTION_PATTERNS: list[tuple[str, str]] = [
    ("wacc", r"wacc"),
    ("ronic", r"ronic|roic"),
    ("terminal_growth", r"terminal\s+growth|терминальн\w*\s+рост\w*|tg|g"),
    ("revenue_growth", r"revenue\s+growth|рост\w*\s+выручки|growth|рост\w*"),
    ("ebit_margin", r"ebit\s+margin|margin|маржа|маржу|маржинальн\w*"),
    ("tax_rate", r"tax\s+rate|tax|ставк\w*\s+налога|налог\w*"),
    ("erp", r"erp"),
    ("beta", r"beta|бета"),
]
_ASSUMPTION_RE = re.compile(
    r"(?<![\w.])(?P<key>" + "|".join(f"(?P<k{i}>{p})" for i, (_, p) in enumerate(ASSUMPTION_PATTERNS))
    + r")\s*(?:(?:для|for)\s+)?(?:(?P<sym>\$?[A-Za-z]{1,5}(?:\.[A-Za-z])?)\s+)?"
    + r"(?:=|:|на|to|в)?\s*(?P<val>-?" + NUM + r")\s*(?P<pct>%)?",
    _FLAGS,
)

# --- field extractors (applied in this order, each match is cut out) ----------
FEES = re.compile(r"(?:комисси\w*|fees?|commission)\s*[:=]?\s*\$?\s*(" + NUM + r")\s*\$?", _FLAGS)
PRICE = re.compile(
    r"(?:\bпо\b|\bat\b|@|\bprice\b|\bцен\w*|\blimit\b|\bлимит\w*)\s*[:=]?\s*\$?\s*(" + NUM + r")\s*\$?",
    _FLAGS,
)
NOTIONAL = re.compile(
    r"(?:\$\s*(" + NUM + r"))|(?:(" + NUM + r")\s*(?:\$|usd\b|долл\w*|бакс\w*))", _FLAGS
)
DATE = re.compile(
    r"\b(сегодня|вчера|позавчера|today|yesterday|\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{1,2}\.\d{2,4})\b"
    r"|(?:\b(?:от|on|date|дата)\s+)(\d{1,2}\.\d{1,2})\b",
    _FLAGS,
)
QTY = re.compile(r"(?<![\w.])(-?" + NUM + r")\s*(?:шт\w*|штук\w*|акци\w*|shares?|x)?(?![\w.])", _FLAGS)
MARKET = re.compile(r"(по\s+рынку|\bmarket\b|рыночн\w*)", _FLAGS)

TICKER = re.compile(r"(?<![\w$@])\$?([A-Za-z]{1,5}(?:\.[A-Za-z])?)(?![\w])")
EN_STOPWORDS = {
    "a", "an", "the", "of", "at", "for", "me", "please", "and", "with", "to", "in", "on",
    "buy", "sell", "bought", "sold", "shares", "share", "stock", "stocks", "x",
    "market", "limit", "order", "usd", "fee", "fees", "commission", "price", "worth",
    "today", "yesterday", "date", "some", "more", "all", "it", "this", "now",
    "value", "valuation", "dcf", "fair", "report", "wacc", "erp", "beta", "tax", "rate",
    "margin", "ebit", "growth", "revenue", "terminal", "tg", "g", "hard", "soft", "ronic", "roic",
    "position", "sector", "ticker", "pls", "set",
}

MENTION = re.compile(r"@\w+")


def normalize(text: str) -> str:
    text = (text or "").replace("ё", "е").replace("Ё", "Е")
    text = MENTION.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.rstrip(".!?;")


def _cut(rx: re.Pattern, s: str) -> tuple[re.Match | None, str]:
    m = rx.search(s)
    if not m:
        return None, s
    return m, s[: m.start()] + " " + s[m.end():]


def find_ticker(s: str) -> str | None:
    cands = [m.group(1) for m in TICKER.finditer(s) if m.group(1).lower() not in EN_STOPWORDS]
    if not cands:
        return None
    upper = [c for c in cands if c.isupper()]
    return (upper or cands)[0]


def _unknown(reason: str) -> dict[str, Any]:
    return {"intent": "unknown", "reason": reason}


def _report(s: str) -> dict[str, Any] | None:
    if not REPORT.search(s):
        return None
    low = s.lower()
    if re.search(r"недел\w*|week\w*", low):
        period = "week"
    elif re.search(r"все\s+время|весь\s+период|за\s+все\b|\ball\b|с\s+начала", low):
        period = "all"
    else:
        period = "day"
    return {"intent": "report", "period": period}


def _set_limit(s: str) -> dict[str, Any] | None:
    if not LIMIT_WORD.search(s):
        return None
    if LIMIT_SECTOR.search(s):
        ltype = "sector_weight"
    elif LIMIT_POSITION.search(s):
        ltype = "position_weight"
    else:
        # "лимит 25%" without a target; a bare "limit 180" belongs to an order
        if "%" not in s or BUY.search(s) or SELL.search(s):
            return None
        ltype = None
    out: dict[str, Any] = {"intent": "set_limit", "hard": bool(HARD.search(s))}
    if ltype:
        out["type"] = ltype
    m = re.search(r"(" + NUM + r")\s*(%)?", s)
    if m:
        out["value"] = m.group(1) + (m.group(2) or "")
    return out


def _set_assumption(s: str) -> dict[str, Any] | None:
    m = _ASSUMPTION_RE.search(s)
    if not m:
        return None
    key = next(name for i, (name, _) in enumerate(ASSUMPTION_PATTERNS) if m.group(f"k{i}"))
    out: dict[str, Any] = {"intent": "set_assumption", "key": key,
                           "value": m.group("val") + (m.group("pct") or "")}
    sym = m.group("sym")
    if sym and sym.lower() in EN_STOPWORDS:
        sym = None
    rest = s[: m.start()] + " " + s[m.end():]
    ticker = sym.lstrip("$") if sym else find_ticker(rest)
    if ticker:
        out["symbol"] = ticker
    return out


def _value_company(s: str) -> dict[str, Any] | None:
    m = VALUE.search(s)
    if not m:
        return None
    out: dict[str, Any] = {"intent": "value_company"}
    ticker = find_ticker(s[: m.start()] + " " + s[m.end():])
    if ticker:
        out["symbol"] = ticker
    return out


def _trade(s: str) -> dict[str, Any] | None:
    if PAST_BUY.search(s) or PAST_SELL.search(s):
        intent, side = "record_trade", "buy" if PAST_BUY.search(s) else "sell"
        verb = PAST_BUY if side == "buy" else PAST_SELL
    elif BUY.search(s) or SELL.search(s):
        intent, side = "place_order", "buy" if BUY.search(s) else "sell"
        verb = BUY if side == "buy" else SELL
    else:
        return None

    _, rest = _cut(verb, s)
    out: dict[str, Any] = {"intent": intent, "side": side}

    m, rest = _cut(FEES, rest)
    if m:
        if intent == "record_trade":
            out["fees"] = m.group(1)
    m, rest = _cut(PRICE, rest)
    if m:
        out["price" if intent == "record_trade" else "limit_price"] = m.group(1)
    if intent == "place_order":
        m, rest = _cut(NOTIONAL, rest)
        if m:
            out["notional"] = m.group(1) or m.group(2)
        m, rest = _cut(MARKET, rest)
        if m:
            out["type"] = "market"
    else:
        m, rest = _cut(DATE, rest)
        if m:
            out["date"] = m.group(1) or m.group(2)
    m, rest = _cut(QTY, rest)
    if m:
        out["qty"] = m.group(1)
    ticker = find_ticker(rest)
    if ticker:
        out["symbol"] = ticker
    return out


DETECTORS = (_report, _set_limit, _set_assumption, _value_company, _trade)


def parse(text: str) -> dict[str, Any]:
    s = normalize(text)
    if not s:
        return _unknown("пустое сообщение")
    if s.startswith("/"):
        return _unknown("это команда, а не фраза")
    for detect in DETECTORS:
        raw = detect(s)
        if raw is not None:
            return raw
    return _unknown("не распознал фразу")
