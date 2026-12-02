"""Phase 2: Backtesting and model-health monitoring.

Compares stored forecasts against realised actuals and persists accuracy
metrics (MAPE, RMSE, directional accuracy) per country / model / horizon.
A simple drift rule flags a model when its MAPE exceeds a threshold.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.forecasting import run_forecast
from app.models import Country, Forecast, ForecastAccuracy, MacroData, Indicator
from app.constants import GDP

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class AccuracyMetrics:
    country_id: int
    model_name: str
    horizon: int
    n: int
    mape: float
    rmse: float
    directional_accuracy: float

    def as_dict(self) -> dict:
        return asdict(self)


def compute_metrics(rows: list[ForecastAccuracy]) -> AccuracyMetrics | None:
    """Aggregate stored per-year rows into summary metrics."""
    if not rows:
        return None
    n = len(rows)
    mape = sum(r.abs_pct_error for r in rows) / n
    rmse = (sum(r.squared_error for r in rows) / n) ** 0.5
    dir_acc = sum(1.0 for r in rows if r.direction_correct) / n
    return AccuracyMetrics(
        country_id=rows[0].country_id,
        model_name=rows[0].model_name,
        horizon=rows[0].horizon,
        n=n,
        mape=round(mape, 4),
        rmse=round(rmse, 2),
        directional_accuracy=round(dir_acc, 4),
    )


def _gdp_indicator_id(db: Session) -> int | None:
    return db.scalar(select(Indicator.id).where(Indicator.code == GDP))


def backtest_country(db: Session, iso3: str, horizon: int | None = None) -> dict:
    """Re-train on data up to year Y and score against actuals for Y+1..Y+h.

    Uses an expanding-window backtest: for each origin year with enough history
    and at least one future actual, fit the model and record errors. Persists
    rows into ``forecast_accuracy`` (idempotent via unique constraint).
    """
    country = db.scalar(select(Country).where(Country.iso3 == iso3))
    if not country:
        raise ValueError(f"Unknown country {iso3}")
    ind_id = _gdp_indicator_id(db)
    if ind_id is None:
        raise ValueError("GDP indicator not seeded")

    rows = db.execute(
        select(MacroData.year, MacroData.value)
        .where(MacroData.country_id == country.id, MacroData.indicator_id == ind_id)
        .order_by(MacroData.year)
    ).all()
    if not rows:
        raise ValueError(f"No GDP data for {iso3}")

    years = [int(y) for y, _ in rows]
    values = [float(v) for _, v in rows]
    h = horizon or settings.backtest_horizon

    import pandas as pd
    series = pd.Series(values, index=years)

    written = 0
    min_train = 12
    # Origin must leave at least 1 actual ahead; step 2 to keep it fast.
    for origin in range(min_train, len(series) - 1, 2):
        train = series.iloc[:origin]
        try:
            res = run_forecast(train, h)
        except Exception as exc:  # noqa: BLE001
            logger.debug("backtest origin %d failed: %s", years[origin - 1], exc)
            continue
        prev_actual = float(train.iloc[-1])
        prev_pred = prev_actual
        for i in range(h):
            target_year = res.years[i]
            if target_year not in years:
                prev_pred = float(res.mean[i])
                continue
            actual = float(series.loc[target_year])
            pred = float(res.mean[i])
            abs_pct = abs(pred - actual) / actual * 100.0 if actual else 0.0
            sq_err = (pred - actual) ** 2
            # Direction: did the model predict the right sign of YoY change?
            dir_ok = (pred - prev_pred) * (actual - prev_actual) >= 0
            db.flush()  # surface pending inserts so the duplicate check sees them
            existing = db.scalar(select(ForecastAccuracy).where(
                ForecastAccuracy.country_id == country.id,
                ForecastAccuracy.model_name == res.model_name,
                ForecastAccuracy.forecast_year == target_year,
                ForecastAccuracy.horizon == h,
            ))
            if existing:
                existing.predicted_gdp = pred
                existing.actual_gdp = actual
                existing.abs_pct_error = abs_pct
                existing.squared_error = sq_err
                existing.direction_correct = dir_ok
            else:
                db.add(ForecastAccuracy(
                    country_id=country.id, model_name=res.model_name,
                    forecast_year=target_year, horizon=h,
                    predicted_gdp=pred, actual_gdp=actual,
                    abs_pct_error=abs_pct, squared_error=sq_err,
                    direction_correct=dir_ok,
                ))
            written += 1
            prev_actual = actual
            prev_pred = pred
    db.commit()
    return {"iso3": iso3, "written": written, "horizon": h}


def model_health(db: Session, iso3: str) -> dict:
    """Return latest accuracy metrics + a traffic-light health flag per model."""
    country = db.scalar(select(Country).where(Country.iso3 == iso3))
    if not country:
        raise ValueError(f"Unknown country {iso3}")
    rows = db.execute(
        select(ForecastAccuracy)
        .where(ForecastAccuracy.country_id == country.id)
        .order_by(ForecastAccuracy.forecast_year)
    ).scalars().all()
    by_model: dict[str, list[ForecastAccuracy]] = {}
    for r in rows:
        by_model.setdefault(r.model_name, []).append(r)

    cards = []
    for model, mrows in by_model.items():
        m = compute_metrics(mrows)
        if not m:
            continue
        if m.mape <= settings.drift_mape_threshold:
            light = "green"
        elif m.mape <= settings.drift_mape_threshold * 2:
            light = "yellow"
        else:
            light = "red"
        cards.append({**m.as_dict(), "health": light})
    return {"iso3": iso3, "models": cards}


def run_backtest_all(db: Session, horizon: int | None = None) -> dict[str, dict]:
    """Backtest every country that has GDP data."""
    ind_id = _gdp_indicator_id(db)
    if ind_id is None:
        return {}
    country_ids = db.execute(
        select(MacroData.country_id).where(MacroData.indicator_id == ind_id).distinct()
    ).all()
    out: dict[str, dict] = {}
    for (cid,) in country_ids:
        country = db.get(Country, cid)
        if not country:
            continue
        try:
            out[country.iso3] = backtest_country(db, country.iso3, horizon)
        except ValueError as exc:
            out[country.iso3] = {"error": str(exc)}
    return out