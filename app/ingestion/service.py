"""Ingestion service: seed reference data and upsert World Bank macro data."""

from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.constants import (
    HF_INDICATORS,
    INDICATORS,
    PILOT_COUNTRIES,
    SECTOR_INDICATORS,
)
from app.ingestion.worldbank import (
    fetch_country_metadata,
    fetch_indicator,
    fetch_indicator_metadata,
)
from app.models import Country, Indicator, MacroData

logger = logging.getLogger(__name__)


def seed_reference_data(db: Session) -> None:
    """Insert pilot countries and indicator definitions if missing."""
    for c in PILOT_COUNTRIES:
        exists = db.scalar(select(Country).where(Country.iso3 == c["iso3"]))
        if not exists:
            db.add(Country(**c))
    for ind in INDICATORS:
        exists = db.scalar(select(Indicator).where(Indicator.code == ind["code"]))
        if not exists:
            db.add(Indicator(**ind))
    db.commit()


def ingest_country(db: Session, iso3: str, start_year: int = 1990, end_year: int = 2024) -> int:
    """Fetch all configured indicators for one country and upsert rows.

    Returns the number of macro_data rows written/updated.
    """
    country = db.scalar(select(Country).where(Country.iso3 == iso3))
    if not country:
        raise ValueError(f"Unknown country {iso3}")

    written = 0
    for ind in INDICATORS:
        indicator = db.scalar(select(Indicator).where(Indicator.code == ind["code"]))
        if not indicator:
            continue
        try:
            records = fetch_indicator(iso3, indicator.code, start_year, end_year)
        except RuntimeError as exc:
            logger.error("skipping %s/%s: %s", iso3, indicator.code, exc)
            continue

        for rec in records:
            try:
                year = int(rec["date"])
                value = float(rec["value"])
            except (KeyError, TypeError, ValueError):
                continue
            existing = db.scalar(
                select(MacroData).where(
                    MacroData.country_id == country.id,
                    MacroData.indicator_id == indicator.id,
                    MacroData.year == year,
                )
            )
            if existing:
                existing.value = value
            else:
                db.add(MacroData(country_id=country.id, indicator_id=indicator.id, year=year, value=value))
            written += 1
        db.commit()
    return written


def ingest_all(db: Session, start_year: int = 1990, end_year: int = 2024) -> dict[str, int]:
    seed_reference_data(db)
    results: dict[str, int] = {}
    for c in PILOT_COUNTRIES:
        results[c["iso3"]] = ingest_country(db, c["iso3"], start_year, end_year)
    return results


# --- Phase 2: Global onboarding + sectoral ----------------------------------
def onboard_countries(db: Session, limit: int | None = None) -> dict[str, int]:
    """Auto-discover World Bank economies and create Country rows.

    Returns {"discovered": n, "created": n}. Existing countries are skipped.
    """
    meta = fetch_country_metadata()
    if limit is not None:
        meta = meta[:limit]
    created = 0
    for c in meta:
        exists = db.scalar(select(Country).where(Country.iso3 == c["iso3"]))
        if exists:
            continue
        db.add(Country(
            iso3=c["iso3"], name=c["name"],
            region=c.get("region"), income_level=c.get("income_level"),
        ))
        created += 1
    db.commit()
    return {"discovered": len(meta), "created": created}


def onboard_indicators(db: Session) -> dict[str, int]:
    """Ensure sectoral + high-frequency indicator definitions exist."""
    created = 0
    for ind in SECTOR_INDICATORS + HF_INDICATORS:
        exists = db.scalar(select(Indicator).where(Indicator.code == ind["code"]))
        if not exists:
            db.add(Indicator(**ind))
            created += 1
    db.commit()
    return {"created": created}


def ingest_sectors(db: Session, iso3: str, start_year: int = 1990,
                   end_year: int = 2024) -> int:
    """Ingest sectoral value-added shares for one country."""
    country = db.scalar(select(Country).where(Country.iso3 == iso3))
    if not country:
        raise ValueError(f"Unknown country {iso3}")
    onboard_indicators(db)
    written = 0
    for ind in SECTOR_INDICATORS:
        indicator = db.scalar(select(Indicator).where(Indicator.code == ind["code"]))
        if not indicator:
            continue
        try:
            records = fetch_indicator(iso3, indicator.code, start_year, end_year)
        except RuntimeError as exc:
            logger.error("skipping sector %s/%s: %s", iso3, indicator.code, exc)
            continue
        for rec in records:
            try:
                year = int(rec["date"])
                value = float(rec["value"])
            except (KeyError, TypeError, ValueError):
                continue
            existing = db.scalar(select(MacroData).where(
                MacroData.country_id == country.id,
                MacroData.indicator_id == indicator.id,
                MacroData.year == year,
            ))
            if existing:
                existing.value = value
            else:
                db.add(MacroData(country_id=country.id, indicator_id=indicator.id,
                                 year=year, value=value))
            written += 1
        db.commit()
    return written