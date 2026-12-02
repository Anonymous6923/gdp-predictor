"""Forecast service: try ARIMA, fall back to naive, shape fan-chart output.

Phase 2 adds an optional ``model`` selector so callers can request the
ensemble forecaster (ARIMA + naive + drift, CV-weighted) explicitly.
"""

from __future__ import annotations

import logging

import pandas as pd

from app.forecasting.arima_model import ArimaForecaster
from app.forecasting.base import ForecastResult
from app.forecasting.ensemble import EnsembleForecaster
from app.forecasting.naive import NaiveForecaster

logger = logging.getLogger(__name__)

_REGISTRY = {
    "arima": ArimaForecaster,
    "naive": NaiveForecaster,
    "ensemble": EnsembleForecaster,
}


def available_models() -> list[str]:
    return list(_REGISTRY.keys())


def run_forecast(history: pd.Series, horizon: int = 5,
                 model: str = "arima") -> ForecastResult:
    """Produce a 5-year (default) forecast with 68%/95% intervals.

    ``model`` selects the forecaster: 'arima' (default), 'naive', or
    'ensemble'. ARIMA/ensemble failures fall back to naive so the API always
    returns a result.
    """
    history = history.dropna().sort_index()
    if history.empty:
        raise ValueError("empty history series")

    forecaster_cls = _REGISTRY.get(model, ArimaForecaster)
    try:
        return forecaster_cls().fit_predict(history, horizon)
    except Exception as exc:  # noqa: BLE001 - deliberate broad fallback
        logger.warning("%s failed (%s); using naive fallback", model, exc)
        return NaiveForecaster().fit_predict(history, horizon)


def to_points(result: ForecastResult, low_confidence_from: int = 4) -> list[dict]:
    """Convert a ForecastResult into API forecast points with fan-chart fields."""
    points = []
    for i, year in enumerate(result.years):
        points.append(
            {
                "year": year,
                "predicted_gdp": result.mean[i],
                "ci_lower": result.lower95[i],
                "ci_upper": result.upper95[i],
                "ci68_lower": result.lower68[i],
                "ci68_upper": result.upper68[i],
                "low_confidence": (i + 1) >= low_confidence_from,
            }
        )
    return points