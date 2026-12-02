"""Phase 2: Nowcasting with a high-frequency bridge equation.

Bridges the 1-2 year World Bank reporting lag by combining the latest annual
GDP growth with momentum from high-frequency proxy indicators (e.g. internet
adoption, renewable electricity, life expectancy). The bridge is a transparent,
deterministic linear combination — no black box.

If no proxy data is available the nowcast gracefully degrades to the latest
annual growth (zero bridge adjustment), so the endpoint always returns a value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.constants import GDP, GDP_GROWTH, HF_INDICATORS
from app.models import Country, Indicator, MacroData, Nowcast

# Bridge sensitivity: pp of GDP growth per 1pp of average proxy momentum.
BRIDGE_BETA = 0.15


@dataclass
class NowcastResult:
    iso3: str
    period: str
    nowcast_growth: float
    annual_anchor_growth: float
    bridge_adjustment: float
    bridge_inputs: dict
    model: str = "bridge-v1"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["bridge_inputs"] = self.bridge_inputs
        return d


def _current_period(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    q = (now.month - 1) // 3 + 1
    return f"{now.year}-Q{q}"


def _indicator_id(db: Session, code: str) -> int | None:
    return db.scalar(select(Indicator.id).where(Indicator.code == code))


def _proxy_momentum(db: Session, country_id: int) -> tuple[float, dict]:
    """Average YoY momentum across available HF proxies + the raw inputs."""
    inputs: dict[str, float] = {}
    momenta: list[float] = []
    for ind in HF_INDICATORS:
        code = ind["code"]
        iid = _indicator_id(db, code)
        if iid is None:
            continue
        rows = db.execute(
            select(MacroData.year, MacroData.value)
            .where(MacroData.country_id == country_id, MacroData.indicator_id == iid)
            .order_by(MacroData.year)
        ).all()
        if len(rows) < 2:
            continue
        s = pd.Series([float(v) for _, v in rows],
                      index=[int(y) for y, _ in rows]).dropna()
        if len(s) < 2:
            continue
        yoy = float(s.pct_change().iloc[-1] * 100.0)
        inputs[code] = round(yoy, 4)
        momenta.append(yoy)
    avg = sum(momenta) / len(momenta) if momenta else 0.0
    return avg, inputs


def compute_nowcast(db: Session, iso3: str, persist: bool = True) -> NowcastResult:
    country = db.scalar(select(Country).where(Country.iso3 == iso3))
    if not country:
        raise ValueError(f"Unknown country {iso3}")

    # Anchor: latest annual GDP growth if present, else latest GDP YoY.
    anchor = None
    g_id = _indicator_id(db, GDP_GROWTH)
    if g_id is not None:
        rows = db.execute(
            select(MacroData.value)
            .where(MacroData.country_id == country.id, MacroData.indicator_id == g_id)
            .order_by(MacroData.year.desc())
        ).all()
        if rows:
            anchor = float(rows[0][0])
    if anchor is None:
        gdp_id = _indicator_id(db, GDP)
        if gdp_id is None:
            raise ValueError(f"No GDP data for {iso3}")
        rows = db.execute(
            select(MacroData.year, MacroData.value)
            .where(MacroData.country_id == country.id, MacroData.indicator_id == gdp_id)
            .order_by(MacroData.year)
        ).all()
        if len(rows) < 2:
            raise ValueError(f"Not enough GDP history for {iso3}")
        s = pd.Series([float(v) for _, v in rows], index=[int(y) for y, _ in rows])
        anchor = float(s.pct_change().iloc[-1] * 100.0)

    momentum, inputs = _proxy_momentum(db, country.id)
    bridge_adj = BRIDGE_BETA * momentum
    nowcast_growth = anchor + bridge_adj

    result = NowcastResult(
        iso3=iso3,
        period=_current_period(),
        nowcast_growth=round(nowcast_growth, 4),
        annual_anchor_growth=round(anchor, 4),
        bridge_adjustment=round(bridge_adj, 4),
        bridge_inputs=inputs,
    )

    if persist:
        existing = db.scalar(select(Nowcast).where(
            Nowcast.country_id == country.id, Nowcast.period == result.period))
        payload = json.dumps(result.bridge_inputs)
        if existing:
            existing.nowcast_growth = result.nowcast_growth
            existing.bridge_inputs = payload
        else:
            db.add(Nowcast(
                country_id=country.id, period=result.period,
                nowcast_growth=result.nowcast_growth, bridge_inputs=payload,
            ))
        db.commit()
    return result