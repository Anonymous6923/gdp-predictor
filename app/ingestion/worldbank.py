"""World Bank Open Data client with disk caching and exponential backoff."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


def _cache_file(iso3: str, indicator: str) -> Path:
    key = hashlib.sha1(f"{iso3}:{indicator}".encode()).hexdigest()[:16]
    return settings.cache_path / f"wb_{iso3}_{indicator}_{key}.json"


def _read_cache(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _write_cache(path: Path, payload: list[dict]) -> None:
    try:
        path.write_text(json.dumps(payload), encoding="utf-8")
    except OSError as exc:  # cache writes are best-effort
        logger.warning("cache write failed for %s: %s", path.name, exc)


def fetch_indicator(iso3: str, indicator: str, start_year: int = 1990, end_year: int = 2024) -> list[dict]:
    """Return raw World Bank records for one country/indicator.

    Falls back to the on-disk cache when the network fails after retries.
    """
    cache = _cache_file(iso3, indicator)
    url = f"{settings.wb_base_url}/country/{iso3}/indicator/{indicator}"
    params = {"format": "json", "per_page": 1000, "date": f"{start_year}:{end_year}"}

    backoff = 1.0
    last_exc: Exception | None = None
    for attempt in range(1, settings.wb_max_retries + 1):
        try:
            resp = httpx.get(url, params=params, timeout=settings.wb_timeout_seconds)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise httpx.HTTPStatusError(
                    f"retryable status {resp.status_code}", request=resp.request, response=resp
                )
            resp.raise_for_status()
            payload = resp.json()
            records = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
            records = [r for r in (records or []) if r.get("value") is not None]
            _write_cache(cache, records)
            return records
        except (httpx.HTTPError, ValueError) as exc:
            last_exc = exc
            logger.warning(
                "WB fetch %s/%s attempt %d/%d failed: %s",
                iso3, indicator, attempt, settings.wb_max_retries, exc,
            )
            if attempt < settings.wb_max_retries:
                time.sleep(backoff)
                backoff *= 2

    cached = _read_cache(cache)
    if cached is not None:
        logger.warning("WB fetch %s/%s exhausted retries; serving cached data", iso3, indicator)
        return cached
    raise RuntimeError(f"World Bank fetch failed for {iso3}/{indicator}: {last_exc}")


def _get_json(url: str, params: dict | None = None) -> object:
    """GET a World Bank endpoint returning parsed JSON, with cache + backoff."""
    cache = _cache_file("meta", hashlib.sha1(url.encode()).hexdigest()[:8])
    backoff = 1.0
    last_exc: Exception | None = None
    for attempt in range(1, settings.wb_max_retries + 1):
        try:
            resp = httpx.get(url, params=params, timeout=settings.wb_timeout_seconds)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise httpx.HTTPStatusError(
                    f"retryable status {resp.status_code}", request=resp.request, response=resp
                )
            resp.raise_for_status()
            payload = resp.json()
            _write_cache(cache, payload if isinstance(payload, list) else [payload])
            return payload
        except (httpx.HTTPError, ValueError) as exc:
            last_exc = exc
            logger.warning("WB meta %s attempt %d/%d failed: %s", url, attempt,
                           settings.wb_max_retries, exc)
            if attempt < settings.wb_max_retries:
                time.sleep(backoff)
                backoff *= 2
    cached = _read_cache(cache)
    if cached is not None:
        logger.warning("WB meta %s exhausted retries; serving cached data", url)
        return cached
    raise RuntimeError(f"World Bank metadata fetch failed for {url}: {last_exc}")


def fetch_country_metadata() -> list[dict]:
    """Return all World Bank economies with region / income-level metadata.

    Each record: {iso3, name, region, income_level}. Aggregates are filtered out.
    """
    payload = _get_json(f"{settings.wb_base_url}/country", {"format": "json", "per_page": 400})
    rows = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
    out: list[dict] = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        region = (r.get("region") or {}).get("value")
        if region == "Aggregates":
            continue
        iso3 = r.get("id")
        name = r.get("name")
        if not iso3 or not name:
            continue
        out.append({
            "iso3": iso3,
            "name": name,
            "region": (r.get("region") or {}).get("value"),
            "income_level": (r.get("incomeLevel") or {}).get("value"),
        })
    return out


def fetch_indicator_metadata() -> list[dict]:
    """Return World Bank indicator definitions {code, name, unit}."""
    payload = _get_json(
        f"{settings.wb_base_url}/indicator",
        {"format": "json", "per_page": 200},
    )
    rows = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
    out: list[dict] = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        code = r.get("id")
        name = r.get("name")
        if not code or not name:
            continue
        out.append({"code": code, "name": name, "unit": r.get("unit") or ""})
    return out