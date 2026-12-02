"""Deterministic, rule-based decision engine (no ML/LLM in the loop)."""

from __future__ import annotations

from app.constants import DEBT, GDP, INFLATION, UNEMPLOYMENT

EXPANSION_GAP = 0.5   # percentage points above historical avg growth
CONTRACTION_GAP = 0.5  # percentage points below historical avg growth


def decide(
    iso3: str,
    history_growth: list[float],
    forecast_growth: list[float],
    macro_state: dict[str, float | None],
) -> dict:
    """Return stance, confidence, rationale bullets and concrete actions."""
    hist_avg = _mean(history_growth) or 0.0
    fcst_avg = _mean(forecast_growth) or hist_avg
    gap = fcst_avg - hist_avg

    inflation = macro_state.get(INFLATION)
    debt = macro_state.get(DEBT)
    unemployment = macro_state.get(UNEMPLOYMENT)

    rationale: list[str] = []
    score = 0.0

    if gap >= EXPANSION_GAP:
        stance = "expansionary"
        score += 2
        rationale.append(
            f"Forecast avg growth {fcst_avg:.2f}% exceeds historical {hist_avg:.2f}% by {gap:.2f}pp."
        )
    elif gap <= -CONTRACTION_GAP:
        stance = "contractionary"
        score -= 2
        rationale.append(
            f"Forecast avg growth {fcst_avg:.2f}% trails historical {hist_avg:.2f}% by {gap:.2f}pp."
        )
    else:
        stance = "neutral"
        rationale.append(
            f"Forecast avg growth {fcst_avg:.2f}% is in line with historical {hist_avg:.2f}%."
        )

    if inflation is not None:
        if inflation > 6.0:
            score -= 1
            rationale.append(f"High inflation ({inflation:.1f}%) argues for caution.")
        elif inflation < 2.0:
            score += 1
            rationale.append(f"Low inflation ({inflation:.1f}%) leaves room to stimulate.")

    if debt is not None and debt > 90.0:
        score -= 1
        rationale.append(f"Elevated public debt ({debt:.1f}% of GDP) limits fiscal space.")

    if unemployment is not None and unemployment > 8.0:
        score += 1
        rationale.append(f"High unemployment ({unemployment:.1f}%) supports expansionary measures.")

    # Confidence from agreement between signals.
    confidence = "high" if abs(score) >= 3 else "medium" if abs(score) >= 2 else "low"

    actions = _actions(stance, inflation, debt)
    return {
        "iso3": iso3,
        "stance": stance,
        "confidence": confidence,
        "rationale": rationale,
        "actions": actions,
    }


def _actions(stance: str, inflation: float | None, debt: float | None) -> list[dict]:
    if stance == "expansionary":
        acts = [
            {"action": "Fiscal", "detail": "Prioritise targeted infrastructure and skills spending."},
            {"action": "Monetary", "detail": "Keep policy rates accommodative while inflation is contained."},
        ]
    elif stance == "contractionary":
        acts = [
            {"action": "Fiscal", "detail": "Consolidate spending; protect growth-critical investment only."},
            {"action": "Monetary", "detail": "Hold or raise rates to anchor inflation expectations."},
        ]
    else:
        acts = [
            {"action": "Fiscal", "detail": "Maintain a neutral stance; smooth cyclical volatility."},
            {"action": "Structural", "detail": "Address supply-side bottlenecks to lift potential growth."},
        ]
    if debt is not None and debt > 90.0:
        acts.append({"action": "Debt", "detail": "Publish a credible medium-term debt-reduction path."})
    return acts


def _mean(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None]
    return sum(clean) / len(clean) if clean else None