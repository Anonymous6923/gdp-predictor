"""Forecasting interfaces and shared types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ForecastResult:
    model_name: str
    years: list[int]
    mean: list[float]
    lower68: list[float]
    upper68: list[float]
    lower95: list[float]
    upper95: list[float]


class BaseForecaster:
    """Interface every forecasting model implements."""

    name: str = "base"

    def fit_predict(self, history, horizon: int) -> ForecastResult:  # noqa: ANN001
        raise NotImplementedError