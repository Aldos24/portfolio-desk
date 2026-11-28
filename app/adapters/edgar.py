"""SEC EDGAR adapter.

ticker -> CIK (company_tickers.json), submissions (SIC, name) and companyfacts (XBRL facts).

SEC requires a descriptive User-Agent (SEC_USER_AGENT). Responses are cached on disk for
24 h (cache/ is git-ignored); requests are throttled to <= 8 per second.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
CACHE_TTL_S = 24 * 3600
TICKERS_TTL_S = 24 * 3600
MIN_INTERVAL_S = 1 / 8          # SEC fair-access: <= 10 req/s, we stay at 8


class SecUnavailable(Exception):
    """SEC is unreachable or not configured."""


@dataclass(frozen=True)
class CompanyInfo:
    ticker: str
    cik: int
    name: str
    sic: int | None
    sic_description: str | None


class SecClient:
    def __init__(self, user_agent: str | None, cache_dir: str | Path = "cache",
                 http: httpx.Client | None = None, timeout: float = 10.0) -> None:
        self.user_agent = user_agent
        self.cache_dir = Path(cache_dir)
        self._http = http
        self.timeout = timeout
        self._lock = threading.Lock()
        self._last_request = 0.0
        self._tickers: dict[str, int] | None = None

    # --- low level --------------------------------------------------------------

    def _client(self) -> httpx.Client:
        if not self.user_agent:
            raise SecUnavailable("SEC_USER_AGENT is not set")
        if self._http is None:
            self._http = httpx.Client(headers={"User-Agent": self.user_agent,
                                               "Accept-Encoding": "gzip, deflate"},
                                      timeout=self.timeout)
        return self._http

    def _get_json(self, url: str) -> Any:
        client = self._client()
        with self._lock:
            wait = MIN_INTERVAL_S - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
        try:
            r = client.get(url)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise SecUnavailable(f"SEC HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise SecUnavailable(f"SEC request failed: {type(exc).__name__}") from exc

    def _cache_file(self, name: str) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir / name

    # --- ticker -> CIK ------------------------------------------------------------

    def ticker_map(self) -> dict[str, int]:
        if self._tickers is not None:
            return self._tickers
        f = self._cache_file("sec_company_tickers.json")
        data = None
        if f.exists() and time.time() - f.stat().st_mtime < TICKERS_TTL_S:
            data = json.loads(f.read_text(encoding="utf-8"))
        else:
            data = self._get_json(TICKERS_URL) or {}
            f.write_text(json.dumps(data), encoding="utf-8")
        self._tickers = {str(v["ticker"]).upper(): int(v["cik_str"]) for v in data.values()}
        return self._tickers

    def cik_for(self, ticker: str) -> int | None:
        return self.ticker_map().get(ticker.upper().replace(".", "-"))

    # --- SIC ------------------------------------------------------------------------

    def sic_for(self, ticker: str) -> tuple[int | None, str | None]:
        """(SIC code, SIC description); (None, None) if unknown (ETF, foreign, not found)."""
        ticker = ticker.upper()
        f = self._cache_file("sec_sic.json")
        cache = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        if ticker in cache:
            sic, desc = cache[ticker]
            return sic, desc
        cik = self.cik_for(ticker)
        sic = desc = None
        if cik is not None:
            sub = self._get_json(SUBMISSIONS_URL.format(cik=cik)) or {}
            raw = str(sub.get("sic") or "").strip()
            sic = int(raw) if raw.isdigit() else None
            desc = sub.get("sicDescription") or None
        cache[ticker] = [sic, desc]
        f.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        return sic, desc

    # --- generic 24h disk cache ---------------------------------------------------

    def _cached_json(self, rel_path: str, url: str, ttl_s: float = CACHE_TTL_S) -> Any:
        f = self.cache_dir / rel_path
        if f.exists() and time.time() - f.stat().st_mtime < ttl_s:
            return json.loads(f.read_text(encoding="utf-8"))
        data = self._get_json(url)
        if data is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(data), encoding="utf-8")
        return data

    # --- submissions / companyfacts -------------------------------------------------

    def submissions(self, cik: int) -> dict | None:
        return self._cached_json(f"submissions/CIK{cik:010d}.json",
                                 SUBMISSIONS_URL.format(cik=cik))

    def company_facts(self, cik: int) -> dict | None:
        """XBRL companyfacts JSON (all reported facts of the company), cached 24 h."""
        return self._cached_json(f"companyfacts/CIK{cik:010d}.json",
                                 COMPANYFACTS_URL.format(cik=cik))

    def company_info(self, ticker: str) -> CompanyInfo | None:
        cik = self.cik_for(ticker)
        if cik is None:
            return None
        sub = self.submissions(cik) or {}
        raw = str(sub.get("sic") or "").strip()
        return CompanyInfo(ticker=ticker.upper(), cik=cik, name=sub.get("name") or ticker.upper(),
                           sic=int(raw) if raw.isdigit() else None,
                           sic_description=sub.get("sicDescription"))
