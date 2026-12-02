"""Scenario engine: apply what-if shocks and re-forecast deterministically.

The MVP re-forecasts by adjusting the base path's growth rate with a constant
shock contribution each year. This keeps the engine auditable and avoids
letting a black box generate the numbers.
"""

from __future__ import annotations

# Elasticities: GDP % impact per unit of shock.
OIL_ELASTICITY = -0.05      # per 1.0 (100%) oil price change (net importer view)
RATE_ELASTICITY = -0.30     # per +1.0pp policy rate
SPEND_MULTIPLIER = 0.50     # per +1.0% of GDP government spending


def apply_shocks(base_levels: list[float], shocks: dict[str, float]) -> list[float]:
    """Return a scenario GDP path given base forecast levels and shocks."""
    if not base_levels:
        return []

    oil = float(shocks.get("oil_price_shock", 0.0))
    rate = float(shocks.get("interest_rate_shock", 0.0))
    spend = float(shocks.get("gov_spend_shock", 0.0))

    growth_adj = (
        oil * OIL_ELASTICITY
        + rate * RATE_ELASTICITY
        + spend * SPEND_MULTIPLIER
    ) / 100.0  # convert percentage-point contribution to a fraction

    # Derive base year-over-year growth factors from the base path.
    prev = base_levels[0] / (1.0 + _implied_growth(base_levels, 0))
    scenario: list[float] = []
    for i, level in enumerate(base_levels):
        base_growth = _implied_growth(base_levels, i)
        scenario_growth = base_growth + growth_adj
        prev = prev * (1.0 + scenario_growth)
        scenario.append(prev)
    return scenario


def _implied_growth(levels: list[float], i: int) -> float:
    if i == 0:
        # Assume the first forecast year grows at the same rate as the second
        # when no prior level is available; otherwise 0.
        if len(levels) > 1 and levels[1]:
            return levels[1] / levels[0] - 1.0 if levels[0] else 0.0
        return 0.0
    if levels[i - 1]:
        return levels[i] / levels[i - 1] - 1.0
    return 0.0