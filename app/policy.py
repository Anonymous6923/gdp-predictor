"""Deterministic policy analytics: driver attribution, goal-seek optimization,
and comparative scenario metrics (Baseline / Active / Optimized).

Everything here is pure, deterministic math built on top of the transparent
elasticities in :mod:`app.scenario`. No ML / LLM / randomness is involved, so
identical inputs always yield identical outputs (auditable by design).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from scipy.optimize import minimize

from app.scenario import (
    OIL_ELASTICITY,
    RATE_ELASTICITY,
    SPEND_MULTIPLIER,
    apply_shocks,
)

# --- Policy bounds (realistic, symmetric) -----------------------------------
RATE_MIN, RATE_MAX = -5.0, 5.0      # policy rate delta, percentage points
SPEND_MIN, SPEND_MAX = -5.0, 5.0    # government spending delta, % of GDP
OIL_MIN, OIL_MAX = -50.0, 100.0     # oil price delta, %

# Variable labels used by the attribution engine and the UI chart.
MOMENTUM = "Historical Momentum"
OIL = "Oil Price"
RATE = "Interest Rate"
SPEND = "Gov Spend"

# Deterministic inflation pass-through constants (pp of inflation per unit).
INFLATION_OIL = 0.02      # per 1.0 (100%) oil price change
INFLATION_RATE = -0.05    # per +1.0pp policy rate (tighter money cools prices)
INFLATION_SPEND = 0.10    # per +1.0% of GDP spending (fiscal impulse)


def _as_dict(shocks: dict[str, float] | None) -> dict[str, float]:
    s = shocks or {}
    return {
        "oil_price_shock": float(s.get("oil_price_shock", 0.0) or 0.0),
        "interest_rate_shock": float(s.get("interest_rate_shock", 0.0) or 0.0),
        "gov_spend_shock": float(s.get("gov_spend_shock", 0.0) or 0.0),
    }


def base_avg_growth(base_levels: list[float]) -> float:
    """Average year-over-year growth (pp) implied by the baseline forecast path."""
    growth = _growth_series(base_levels)
    return sum(growth) / len(growth) if growth else 0.0


def _growth_series(levels: list[float]) -> list[float]:
    growth: list[float] = []
    prev: float | None = None
    for level in levels:
        if prev is not None and prev:
            growth.append((level / prev - 1.0) * 100.0)
        prev = level
    # If we could not derive a first-year growth (single point), fall back to 0.
    return growth


def scenario_avg_growth(base_levels: list[float], shocks: dict[str, float] | None) -> float:
    """Average growth (pp) of a shocked path. Exact & deterministic."""
    s = _as_dict(shocks)
    adj_pp = (
        s["oil_price_shock"] * OIL_ELASTICITY
        + s["interest_rate_shock"] * RATE_ELASTICITY
        + s["gov_spend_shock"] * SPEND_MULTIPLIER
    )
    return base_avg_growth(base_levels) + adj_pp


# --- Driver attribution ------------------------------------------------------
@dataclass
class Attribution:
    variable: str
    pp: float

    def as_dict(self) -> dict:
        return {"variable": self.variable, "pp": round(self.pp, 6)}


def attribute(base_levels: list[float], shocks: dict[str, float] | None) -> list[Attribution]:
    """Return the exact pp contribution of each driver to the 5-yr avg growth.

    The contributions sum *exactly* to the scenario's 5-year average growth:
        momentum + oil + rate + spend == scenario_avg_growth.
    """
    s = _as_dict(shocks)
    return [
        Attribution(MOMENTUM, base_avg_growth(base_levels)),
        Attribution(OIL, s["oil_price_shock"] * OIL_ELASTICITY),
        Attribution(RATE, s["interest_rate_shock"] * RATE_ELASTICITY),
        Attribution(SPEND, s["gov_spend_shock"] * SPEND_MULTIPLIER),
    ]


# --- Goal-seek policy optimizer ---------------------------------------------
@dataclass
class OptimizeResult:
    target_growth: float
    rate_delta: float
    spend_delta: float
    achieved_growth: float
    feasible: bool
    oil_price_shock: float = 0.0
    message: str = ""

    def as_dict(self) -> dict:
        return {
            "target_growth": round(self.target_growth, 6),
            "rate_delta": round(self.rate_delta, 6),
            "spend_delta": round(self.spend_delta, 6),
            "achieved_growth": round(self.achieved_growth, 6),
            "feasible": self.feasible,
            "oil_price_shock": round(self.oil_price_shock, 6),
            "message": self.message,
        }


def optimize_policy(
    base_levels: list[float],
    target_growth: float,
    oil_price_shock: float = 0.0,
    rate_bounds: tuple[float, float] = (RATE_MIN, RATE_MAX),
    spend_bounds: tuple[float, float] = (SPEND_MIN, SPEND_MAX),
) -> OptimizeResult:
    """Solve for the min-cost (rate, spend) mix that hits ``target_growth``.

    The scenario 5-yr average growth is linear in the two policy levers:
        avg = base_avg + oil*OIL_ELAST + rate*RATE_ELAST + spend*SPEND_MULT
    We minimise a normalised quadratic policy cost ``(rate/5)^2 + (spend/5)^2``
    subject to the equality constraint and box bounds, via SLSQP. The solution
    is unique and deterministic.
    """
    oil = float(oil_price_shock)
    base = base_avg_growth(base_levels)
    # Residual the two levers must jointly supply (in pp).
    residual = target_growth - base - oil * OIL_ELASTICITY

    r_lo, r_hi = rate_bounds
    s_lo, s_hi = spend_bounds

    def objective(x: list[float]) -> float:
        rate, spend = x
        return (rate / 5.0) ** 2 + (spend / 5.0) ** 2

    def constraint(x: list[float]) -> float:
        rate, spend = x
        return rate * RATE_ELASTICITY + spend * SPEND_MULTIPLIER - residual

    # Start from a feasible-ish interior point (midpoint of bounds).
    x0 = [(r_lo + r_hi) / 2.0, (s_lo + s_hi) / 2.0]
    res = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[(r_lo, r_hi), (s_lo, s_hi)],
        constraints=[{"type": "eq", "fun": constraint}],
        options={"ftol": 1e-12, "maxiter": 500},
    )

    rate = float(res.x[0]) if res.success or res.x is not None else x0[0]
    spend = float(res.x[1]) if res.success or res.x is not None else x0[1]
    # Clamp to bounds to defeat any tiny numerical overshoot.
    rate = min(max(rate, r_lo), r_hi)
    spend = min(max(spend, s_lo), s_hi)

    achieved = base + oil * OIL_ELASTICITY + rate * RATE_ELASTICITY + spend * SPEND_MULTIPLIER
    feasible = abs(achieved - target_growth) <= 1e-3
    if feasible:
        msg = "Target achievable within policy bounds."
    else:
        gap = achieved - target_growth
        msg = (
            f"Target not fully reachable within bounds; closest mix reaches "
            f"{achieved:.2f}% ({gap:+.2f}pp vs target)."
        )

    return OptimizeResult(
        target_growth=target_growth,
        rate_delta=rate,
        spend_delta=spend,
        achieved_growth=achieved,
        feasible=feasible,
        oil_price_shock=oil,
        message=msg,
    )


# --- Comparative scenario metrics -------------------------------------------
@dataclass
class ScenarioMetrics:
    label: str
    avg_growth: float
    cumulative_gdp: float
    inflation: float
    risk_score: float
    path: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "avg_growth": round(self.avg_growth, 6),
            "cumulative_gdp": round(self.cumulative_gdp, 2),
            "inflation": round(self.inflation, 6),
            "risk_score": round(self.risk_score, 4),
            "path": [round(v, 2) for v in self.path],
        }


def _inflation_estimate(base_inflation: float, shocks: dict[str, float]) -> float:
    s = _as_dict(shocks)
    return (
        base_inflation
        + s["oil_price_shock"] * INFLATION_OIL
        + s["interest_rate_shock"] * INFLATION_RATE
        + s["gov_spend_shock"] * INFLATION_SPEND
    )


def _risk_score(growth_path: list[float], inflation: float, shocks: dict[str, float]) -> float:
    """Deterministic 0-100 composite risk score (higher = riskier)."""
    s = _as_dict(shocks)
    inflation_penalty = max(0.0, inflation - 2.0) * 6.0
    external_penalty = abs(s["oil_price_shock"]) * 0.4
    growth = _growth_series(growth_path)
    mean = sum(growth) / len(growth) if growth else 0.0
    var = sum((g - mean) ** 2 for g in growth) / len(growth) if growth else 0.0
    vol_penalty = (var ** 0.5) * 5.0
    score = inflation_penalty + external_penalty + vol_penalty
    return min(100.0, max(0.0, score))


def _metrics(label: str, base_levels: list[float], base_inflation: float,
             shocks: dict[str, float]) -> ScenarioMetrics:
    path = apply_shocks(base_levels, shocks)
    return ScenarioMetrics(
        label=label,
        avg_growth=scenario_avg_growth(base_levels, shocks),
        cumulative_gdp=sum(path),
        inflation=_inflation_estimate(base_inflation, shocks),
        risk_score=_risk_score(path, base_inflation, shocks),
        path=path,
    )


def compare_scenarios(
    base_levels: list[float],
    base_inflation: float,
    active_shocks: dict[str, float] | None,
    target_growth: float | None = None,
) -> dict:
    """Return Baseline / Active / Optimized metric cards.

    ``Optimized`` is the goal-seek solution for ``target_growth`` (falling back
    to the active oil shock). If no target is supplied, Optimized mirrors Active.
    """
    active = _as_dict(active_shocks)
    baseline = _metrics("Baseline", base_levels, base_inflation, {})
    active_m = _metrics("Active Scenario", base_levels, base_inflation, active)

    if target_growth is None:
        optimized_m = _metrics("Optimized Policy", base_levels, base_inflation, active)
        opt_result = None
    else:
        opt_result = optimize_policy(
            base_levels, target_growth, oil_price_shock=active["oil_price_shock"]
        )
        optimized_shocks = {
            "oil_price_shock": active["oil_price_shock"],
            "interest_rate_shock": opt_result.rate_delta,
            "gov_spend_shock": opt_result.spend_delta,
        }
        optimized_m = _metrics("Optimized Policy", base_levels, base_inflation, optimized_shocks)

    return {
        "baseline": baseline.as_dict(),
        "active": active_m.as_dict(),
        "optimized": optimized_m.as_dict(),
        "optimize": opt_result.as_dict() if opt_result else None,
    }