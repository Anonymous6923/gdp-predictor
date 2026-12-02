"""Feature engineering: YoY growth, moving averages, and macro ratios."""

from __future__ import annotations

import pandas as pd

from app.constants import DEBT, GDP, GDP_PC, INFLATION, POPULATION, UNEMPLOYMENT


def add_features(wide: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the wide macro frame with derived feature columns."""
    df = wide.copy().sort_index()

    if GDP in df.columns:
        df["gdp_yoy"] = df[GDP].pct_change() * 100.0
        df["gdp_ma3"] = df[GDP].rolling(3, min_periods=1).mean()
        df["gdp_ma5"] = df[GDP].rolling(5, min_periods=1).mean()

    if GDP in df.columns and POPULATION in df.columns:
        df["gdp_per_capita_calc"] = df[GDP] / df[POPULATION]

    # Debt service pressure: debt % of GDP combined with inflation.
    if DEBT in df.columns and INFLATION in df.columns:
        df["debt_inflation"] = df[DEBT] + df[INFLATION]

    # Labour slack proxy.
    if UNEMPLOYMENT in df.columns:
        df["uemp_ma3"] = df[UNEMPLOYMENT].rolling(3, min_periods=1).mean()

    return df


def latest_macro_state(wide: pd.DataFrame) -> dict[str, float | None]:
    """Return the most recent non-null value for each key indicator."""
    state: dict[str, float | None] = {}
    for col in [GDP, GDP_PC, INFLATION, UNEMPLOYMENT, DEBT, POPULATION]:
        if col in wide.columns:
            series = wide[col].dropna()
            state[col] = float(series.iloc[-1]) if not series.empty else None
    return state