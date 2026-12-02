"""Phase 2: Narrative explanation layer (RAG-style, LLM-optional).

Design contract (critical):
  * The numeric forecast, scenario and policy logic remain 100% deterministic
    and rule-based. This module ONLY turns already-computed numbers into prose.
  * When ``LLM_ENABLED`` is false or no API key is configured, a deterministic
    template narrative is produced. Identical inputs -> identical text, so the
    layer is fully reproducible and testable without any network access.
  * When enabled, the same structured facts are sent to the configured provider
    and the returned text is used verbatim. A failure falls back to the template.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class NarrativeFacts:
    """Structured, already-computed facts fed to the narrator."""

    iso3: str
    country_name: str
    stance: str
    confidence: str
    horizon: int
    hist_avg_growth: float
    forecast_avg_growth: float
    latest_inflation: float | None
    latest_debt: float | None
    latest_unemployment: float | None
    drivers: list[dict] = field(default_factory=list)
    rationale: list[str] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)
    model_name: str = "arima"

    def as_prompt_context(self) -> str:
        return json.dumps({
            "country": self.country_name,
            "iso3": self.iso3,
            "stance": self.stance,
            "confidence": self.confidence,
            "horizon_years": self.horizon,
            "historical_avg_growth_pct": round(self.hist_avg_growth, 3),
            "forecast_avg_growth_pct": round(self.forecast_avg_growth, 3),
            "latest_inflation_pct": _r(self.latest_inflation),
            "latest_debt_pct_gdp": _r(self.latest_debt),
            "latest_unemployment_pct": _r(self.latest_unemployment),
            "growth_drivers": self.drivers,
            "rule_rationale": self.rationale,
            "recommended_actions": self.actions,
            "forecast_model": self.model_name,
        }, indent=2)


def _r(v: float | None) -> float | None:
    return None if v is None else round(v, 3)


def _template_narrative(f: NarrativeFacts) -> str:
    """Deterministic, readable briefing built purely from the facts."""
    gap = f.forecast_avg_growth - f.hist_avg_growth
    direction = "above" if gap >= 0 else "below"
    lines: list[str] = []
    lines.append(
        f"**{f.country_name} — {f.horizon}-year GDP outlook.** "
        f"The {f.stance} stance is driven by forecast average growth of "
        f"{f.forecast_avg_growth:.2f}%, which is {abs(gap):.2f}pp {direction} "
        f"the historical average of {f.hist_avg_growth:.2f}% "
        f"(model: {f.model_name}; confidence: {f.confidence})."
    )
    if f.latest_inflation is not None:
        lines.append(
            f"Latest inflation is {f.latest_inflation:.1f}%"
            + (" (elevated, argues for caution)." if f.latest_inflation > 6.0
               else " (contained, leaves room to stimulate)." if f.latest_inflation < 2.0
               else " (within a comfortable range).")
        )
    if f.latest_debt is not None:
        lines.append(
            f"Public debt stands at {f.latest_debt:.1f}% of GDP"
            + (", which limits fiscal space." if f.latest_debt > 90.0
               else ", leaving moderate fiscal space.")
        )
    if f.latest_unemployment is not None:
        lines.append(f"Unemployment is {f.latest_unemployment:.1f}%.")
    if f.drivers:
        parts = [f"{d['variable']} {d['pp']:+.2f}pp" for d in f.drivers]
        lines.append("Growth bridge (5-yr avg): " + "; ".join(parts) + ".")
    if f.actions:
        acts = "; ".join(f"{a['action']}: {a['detail']}" for a in f.actions)
        lines.append(f"Recommended actions — {acts}.")
    return "\n\n".join(lines)


def _llm_narrative(f: NarrativeFacts) -> str | None:
    """Call the configured LLM provider. Returns None on any failure."""
    if not settings.llm_enabled or not settings.llm_api_key:
        return None
    try:
        import httpx

        context = f.as_prompt_context()
        system = (
            "You are a senior macroeconomist writing a concise, plain-English "
            "briefing for a policy maker. Explain ONLY the provided numbers. "
            "Do not invent figures. 3-5 short paragraphs."
        )
        if settings.llm_provider.lower().startswith("anthropic"):
            resp = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": settings.llm_api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": settings.llm_model,
                    "max_tokens": 600,
                    "system": system,
                    "messages": [{"role": "user", "content": context}],
                },
                timeout=settings.llm_timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            return "".join(b.get("text", "") for b in data.get("content", [])).strip() or None
        # Default: OpenAI-compatible chat completions.
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            json={
                "model": settings.llm_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": context},
                ],
                "max_tokens": 600,
            },
            timeout=settings.llm_timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip() or None
    except Exception as exc:  # noqa: BLE001 - any failure -> template fallback
        logger.warning("LLM narrative failed (%s); using template", exc)
        return None


def build_narrative(facts: NarrativeFacts) -> dict:
    """Return {narrative, source} where source is 'llm' or 'template'."""
    text = _llm_narrative(facts)
    if text:
        return {"narrative": text, "source": "llm"}
    return {"narrative": _template_narrative(facts), "source": "template"}