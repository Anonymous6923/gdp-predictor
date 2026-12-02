"""Phase 2: Ensemble forecaster with time-series cross-validation.

Fits a small library of candidate forecasters (ARIMA, naive, drift, seasonal-
naive-by-trend) and selects per-origin the model with the lowest back%/MAPE
using an expanding-window CV. The final forecast is an inverse-error weighted
combination of the candidates, with intervals widened to reflect model
disagreement. Fully deterministic given the same history.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from app.forecasting.arima_model import ArimaForecaster
from app.forecasting.base import BaseForecaster, ForecastResult
from app.forecasting.naive import NaiveForecaster

logger = logging.getLogger(__name__)


class DriftForecaster(BaseForecaster):
    """Last value + average historical drift (linear trend extrapolation)."""

    name = "drift"

    def fit_predict(self, history, horizon: int) -> ForecastResult:  # noqa: ANN001
        values = np.asarray(history, dtype=float)
        n = len(values)
        last = float(values[-1])
        slope = (values[-1] - values[0]) / (n - 1) if n > 1 else 0.0
        years = list(range(int(history.index[-1]) + 1,
                           int(history.index[-1]) + 1 + horizon))
        mean = [last + slope * (i + 1) for i in range(horizon)]
        sigma = float(np.std(np.diff(values))) if n > 1 else abs(last) * 0.05
        steps = np.arange(1, horizon + 1)
        b95 = 1.96 * sigma * np.sqrt(steps)
        b68 = 1.0 * sigma * np.sqrt(steps)
        return ForecastResult(
            model_name=self.name, years=years, mean=mean,
            lower68=[m - b for m, b in zip(mean, b68)],
            upper68=[m + b for m, b in zip(mean, b68)],
            lower95=[m - b for m, b in zip(mean, b95)],
            upper95=[m + b for m, b in zip(mean, b95)],
        )


def _candidates() -> list[BaseForecaster]:
    return [ArimaForecaster(), NaiveForecaster(), DriftForecaster()]


def _cv_errors(history: pd.Series, horizon: int, min_train: int = 12) -> dict[str, float]:
    """Expanding-window CV: mean absolute percentage error per candidate."""
    errors: dict[str, list[float]] = {c.name: [] for c in _candidates()}
    n = len(history)
    if n < min_train + 1:
        return {name: 1e9 for name in errors}
    for origin in range(min_train, n):
        train = history.iloc[:origin]
        actual_window = history.iloc[origin:origin + horizon]
        if actual_window.empty:
            continue
        for cand in _candidates():
            try:
                res = cand.fit_predict(train, len(actual_window))
                for i, actual in enumerate(actual_window.values):
                    pred = res.mean[i]
                    if actual:
                        errors[cand.name].append(abs(pred - actual) / actual * 100.0)
            except Exception:  # noqa: BLE001
                errors[cand.name].append(1e9)
    return {name: (sum(v) / len(v) if v else 1e9) for name, v in errors.items()}


class EnsembleForecaster(BaseForecaster):
    name = "ensemble"

    def __init__(self, min_train: int = 12):
        self.min_train = min_train

    def fit_predict(self, history, horizon: int) -> ForecastResult:  # noqa: ANN001
        history = history.dropna().sort_index()
        if len(history) < self.min_train:
            raise ValueError("not enough history for ensemble")

        cv = _cv_errors(history, horizon, self.min_train)
        # Inverse-error weights (softmax-free, stable). Guard against div-by-zero.
        inv = {name: 1.0 / max(err, 1e-6) for name, err in cv.items()}
        total = sum(inv.values())
        weights = {name: w / total for name, w in inv.items()}

        results: dict[str, ForecastResult] = {}
        for cand in _candidates():
            try:
                results[cand.name] = cand.fit_predict(history, horizon)
            except Exception as exc:  # noqa: BLE001
                logger.debug("ensemble candidate %s failed: %s", cand.name, exc)

        if not results:
            return NaiveForecaster().fit_predict(history, horizon)

        years = next(iter(results.values())).years
        mean = np.zeros(horizon)
        lower68 = np.zeros(horizon)
        upper68 = np.zeros(horizon)
        lower95 = np.zeros(horizon)
        upper95 = np.zeros(horizon)
        for name, res in results.items():
            w = weights.get(name, 0.0)
            mean += w * np.asarray(res.mean)
            lower68 += w * np.asarray(res.lower68)
            upper68 += w * np.asarray(res.upper68)
            lower95 += w * np.asarray(res.lower95)
            upper95 += w * np.asarray(res.upper95)

        # Widen intervals by model disagreement (std across candidates' means).
        means_matrix = np.vstack([np.asarray(r.mean) for r in results.values()])
        disagreement = means_matrix.std(axis=0)
        lower68 = lower68 - 0.5 * disagreement
        upper68 = upper68 + 0.5 * disagreement
        lower95 = lower95 - disagreement
        upper95 = upper95 + disagreement

        return ForecastResult(
            model_name=self.name, years=years,
            mean=mean.tolist(),
            lower68=lower68.tolist(), upper68=upper68.tolist(),
            lower95=lower95.tolist(), upper95=upper95.tolist(),
        )

    def weights(self, history: pd.Series, horizon: int) -> dict[str, float]:
        cv = _cv_errors(history.dropna().sort_index(), horizon, self.min_train)
        inv = {name: 1.0 / max(err, 1e-6) for name, err in cv.items()}
        total = sum(inv.values())
        return {name: round(w / total, 4) for name, w in inv.items()}