"""Read helpers that turn macro_data rows into pandas objects."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.constants import (
    DEBT,
    GDP,
    GDP_PC,
    GDP_GROWTH,
    INFLATION,
    POPULATION,
    UNEMPLOYMENT,
)
from app.models import Country, Indicator, MacroData


def _indicator_ids(db: Session) -> dict[str, int]:
    rows = db.execute(select(Indicator.code, Indicator.id)).all()
    return {code: iid for code, iid in rows}


def load_country_series(db: Session, iso3: str) -> pd.DataFrame:
    """Return a wide DataFrame indexed by year with one column per indicator code."""
    country = db.scalar(select(Country).where(Country.iso3 == iso3))
    if not country:
        raise ValueError(f"Unknown country {iso3}")

    id_map = _indicator_ids(db)
    code_by_id = {v: k for k, v in id_map.items()}

    rows = db.execute(
        select(MacroData.year, MacroData.indicator_id, MacroData.value).where(
            MacroData.country_id == country.id
        )
    ).all()
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=["year", "indicator_id", "value"])
    df["code"] = df["indicator_id"].map(code_by_id)
    wide = df.pivot_table(index="year", columns="code", values="value").sort_index()
    wide.index.name = "year"
    return wide


def gdp_series(db: Session, iso3: str) -> pd.Series:
    wide = load_country_series(db, iso3)
    if GDP not in wide.columns:
        raise ValueError(f"No GDP data for {iso3}")
    s = wide[GDP].dropna()
    s.index = s.index.astype(int)
    return s