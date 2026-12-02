"""Pure, deterministic unit tests for the policy analytics module."""

from __future__ import annotations

import math

from app import policy


def _levels(rate: float = 0.03, n: int = 5, start: float = 1.0e12) -> list[float]:
    return [start * math.exp(rate * i) for i in range(1, n + 1)]


def test_attribution_sums_to_scenario_growth():
    levels = _levels()
    shocks = {"oil_price_shock": 20.0, "interest_rate_shock": -1.0, "gov_spend_shock": 2.0}
    drivers = policy.attribute(levels, shocks)
    total = sum(d.pp for d in drivers)
    assert abs(total - policy.scenario_avg_growth(levels, shocks)) < 1e-9


def test_attribution_zero_shocks_is_all_momentum():
    levels = _levels()
    drivers = policy.attribute(levels, {})
    momentum = next(d for d in drivers if d.variable == policy.MOMENTUM)
    assert abs(momentum.pp - policy.base_avg_growth(levels)) < 1e-9
    for d in drivers:
        if d.variable != policy.MOMENTUM:
            assert d.pp == 0.0


def test_rate_hike_lowers_growth():
    levels = _levels()
    base = policy.base_avg_growth(levels)
    shocked = policy.scenario_avg_growth(levels, {"interest_rate_shock": 2.0})
    assert shocked < base


def test_optimize_is_deterministic_and_hits_target():
    levels = _levels()
    a = policy.optimize_policy(levels, 6.5)
    b = policy.optimize_policy(levels, 6.5)
    assert a.rate_delta == b.rate_delta
    assert a.spend_delta == b.spend_delta
    assert a.feasible
    assert abs(a.achieved_growth - 6.5) < 1e-6


def test_optimize_clamps_to_bounds_for_unreachable_target():
    levels = _levels()
    res = policy.optimize_policy(levels, 999.0)
    assert not res.feasible
    assert policy.RATE_MIN <= res.rate_delta <= policy.RATE_MAX
    assert policy.SPEND_MIN <= res.spend_delta <= policy.SPEND_MAX


def test_risk_score_is_bounded():
    levels = _levels()
    for oil in (-50.0, 0.0, 100.0):
        m = policy._metrics("x", levels, 2.5, {"oil_price_shock": oil})
        assert 0.0 <= m.risk_score <= 100.0


def test_compare_scenarios_keys_present():
    levels = _levels()
    out = policy.compare_scenarios(levels, 2.5, {"gov_spend_shock": 1.0}, target_growth=5.0)
    assert set(out) == {"baseline", "active", "optimized", "optimize"}
    assert out["optimize"] is not None