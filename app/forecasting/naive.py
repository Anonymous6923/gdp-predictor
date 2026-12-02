"""Naive fallback forecaster: repeat last value with widening intervals."""

from __future__ import annotations

import numpy as np

from app.forecasting.base import BaseForecaster, ForecastResult


class NaiveForecaster(BaseForecaster):
    name = "naive"

    def fit_predict(self, history, horizon: int) -> ForecastResult:  # noqa: ANN001
        values = np.asarray(history, dtype=float)
        last = float(values[-1])
        years = list(range(int(history.index[-1]) + 1, int(history.index[-1]) + 1 + horizon))

        mean = [last] * horizon
        # Uncertainty grows with sqrt(step) using historical volatility.
        sigma = float(np.std(np.diff(values))) if len(values) > 1 else abs(last) * 0.05
        steps = np.arange(1, horizon + 1)
        band95 = 1.96 * sigma * np.sqrt(steps)
        band68 = 1.0 * sigma * np.sqrt(steps)

        return ForecastResult(
            model_name=self.name,
            years=years,
            mean=mean,
            lower68=[m - b for m, b in zip(mean, band68)],
            upper68=[m + b for m, b in zip(mean, band68)],
            lower95=[m - b for m, b in zip(mean, band95)],
            upper95=[m + b for m, b in zip(mean, band95)],
        )