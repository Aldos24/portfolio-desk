"""FRED adapter: risk-free rate (DGS10, 10-year Treasury yield).

Without FRED_API_KEY, or on any error, the caller falls back to RF_FALLBACK.
"""
from __future__ import annotations

import logging
import time
from decimal import Decimal, InvalidOperation

import httpx

log = logging.getLogger(__name__)

OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
CACHE_TTL_S = 6 * 3600


class FredClient:
    def __init__(self, api_key: str | None, http: httpx.Client | None = None,
                 timeout: float = 10.0) -> None:
        self.api_key = api_key
        self._http = http
        self.timeout = timeout
        self._cache: dict[str, tuple[float, Decimal]] = {}

    def latest(self, series_id: str = "DGS10") -> Decimal | None:
        """Latest observation as a fraction (4.25 -> 0.0425), None if unavailable."""
        if not self.api_key:
            return None
        hit = self._cache.get(series_id)
        if hit and time.monotonic() - hit[0] < CACHE_TTL_S:
            return hit[1]
        params = {"series_id": series_id, "api_key": self.api_key, "file_type": "json",
                  "sort_order": "desc", "limit": 10}
        try:
            http = self._http or httpx.Client(timeout=self.timeout)
            r = http.get(OBSERVATIONS_URL, params=params)
            r.raise_for_status()
            for obs in r.json().get("observations", []):
                value = obs.get("value")
                if value and value != ".":            # "." = no data for that day
                    rate = Decimal(value) / 100
                    self._cache[series_id] = (time.monotonic(), rate)
                    return rate
        except (httpx.HTTPError, ValueError, InvalidOperation) as exc:
            log.warning("FRED %s unavailable: %s", series_id, type(exc).__name__)
        return None


def risk_free_rate(fred: FredClient | None, fallback: Decimal) -> tuple[Decimal, str]:
    """(annual rf, source label)."""
    rate = fred.latest("DGS10") if fred is not None else None
    if rate is not None:
        return rate, "FRED DGS10"
    return fallback, "RF_FALLBACK"
