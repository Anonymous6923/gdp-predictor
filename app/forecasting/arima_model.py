"""ARIMA forecaster with small AIC grid search and log-space positivity."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from app.forecasting.base import BaseForecaster, ForecastResult

logger = logging.getLogger(__name__)


class ArimaForecaster(BaseForecaster):
    name = "arima"

    def __init__(self, min_train: int = 12):
        self.min_train = min_train

    def _best_order(self, log_values: np.ndarray) -> tuple[int, int, int]:
        best_order = (1, 1, 1)
        best_aic = np.inf
        for p in range(0, 2):
            for d in range(0, 2):
                for q in range(0, 2):
                    try:
                        res = ARIMA(log_values, order=(p, d, q)).fit()
                        if res.aic < best_aic:
                            best_aic = res.aic
                            best_order = (p, d, q)
                    except Exception:  # noqa: BLE001 - skip non-converging orders
                        continue
        return best_order

    def fit_predict(self, history, horizon: int) -> ForecastResult:  # noqa: ANN001
        values = np.asarray(history, dtype=float)
        if len(values) < self.min_train:
            raise ValueError(f"not enough history ({len(values)} < {self.min_train})")

        log_values = np.log(np.clip(values, 1e-6, None))
        order = self._best_order(log_values)
        result = ARIMA(log_values, order=order).fit()

        fc = result.get_forecast(steps=horizon)
        mean_log = np.asarray(fc.predicted_mean, dtype=float)
        ci95 = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
        ci68 = np.asarray(fc.conf_int(alpha=0.32), dtype=float)

        years = list(range(int(history.index[-1]) + 1, int(history.index[-1]) + 1 + horizon))
        return ForecastResult(
            model_name=self.name,
            years=years,
            mean=np.exp(mean_log).tolist(),
            lower68=np.exp(ci68[:, 0]).tolist(),
            upper68=np.exp(ci68[:, 1]).tolist(),
            lower95=np.exp(ci95[:, 0]).tolist(),
            upper95=np.exp(ci95[:, 1]).tolist(),
        )