"""Shared builders that turn DB data into API response payloads."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from sqlalchemy import func
from sqlalchemy.orm import Session

from app import data, features, policy
from app.auth import Identity, audit, create_user, generate_api_key, require_role
from app.constants import (
    DEBT,
    GDP,
    GDP_PC,
    INFLATION,
    SECTOR_AGRICULTURE,
    SECTOR_INDUSTRY,
    SECTOR_SERVICES,
    UNEMPLOYMENT,
)
from app.decision import decide
from app.explain import NarrativeFacts, build_narrative
from app.forecasting import run_forecast, to_points
from app.models import (
    Country,
    Decision,
    Forecast,
    MacroData,
    SavedScenario,
    User,
    Workspace,
)
from app.schemas import (
    CompareOut,
    CompareScenariosOut,
    CountryOut,
    CreateUserRequest,
    CreateWorkspaceRequest,
    DecisionOut,
    ExplainOut,
    ForecastOut,
    HistoryPoint,
    NarrativeOut,
    OptimizeOut,
    SavedScenarioOut,
    SaveScenarioRequest,
    SectorForecastPoint,
    SectoralForecastOut,
    UserOut,
    WorkspaceOut,
)


def list_countries(db: Session) -> list[CountryOut]:
    rows = db.query(Country).order_by(Country.name).all()
    return [CountryOut.model_validate(r) for r in rows]


def _history_points(wide: pd.DataFrame) -> list[HistoryPoint]:
    points: list[HistoryPoint] = []
    for year, row in wide.iterrows():
        points.append(
            HistoryPoint(
                year=int(year),
                gdp=_num(row.get(GDP)),
                gdp_per_capita=_num(row.get(GDP_PC)),
                inflation=_num(row.get(INFLATION)),
                unemployment=_num(row.get(UNEMPLOYMENT)),
                debt_to_gdp=_num(row.get(DEBT)),
            )
        )
    return points


def load_history(db: Session, iso3: str) -> list[HistoryPoint]:
    """Return historical indicator points without training any model."""
    country = db.query(Country).filter(Country.iso3 == iso3).first()
    if not country:
        raise ValueError(f"Unknown country {iso3}")
    return _history_points(data.load_country_series(db, iso3))


def _macro_timestamp(db: Session, country_id: int) -> datetime | None:
    return db.query(func.max(MacroData.created_at)).filter(
        MacroData.country_id == country_id
    ).scalar()


def _load_cached_forecast(
    db: Session, country_id: int, last_year: int, horizon: int
) -> tuple[str, list[dict]] | None:
    """Return (model_name, points) if a fresh forecast covering the horizon exists."""
    rows = (
        db.query(Forecast)
        .filter(Forecast.country_id == country_id)
        .order_by(Forecast.forecast_year)
        .all()
    )
    if not rows:
        return None
    macro_ts = _macro_timestamp(db, country_id)
    forecast_ts = max(r.created_at for r in rows if r.created_at)
    if macro_ts and forecast_ts and forecast_ts < macro_ts:
        return None  # macro data is newer than the stored forecast
    needed = set(range(last_year + 1, last_year + 1 + horizon))
    have = {r.forecast_year: r for r in rows}
    if not needed.issubset(have.keys()):
        return None
    points = [
        {
            "year": r.forecast_year,
            "predicted_gdp": r.predicted_gdp,
            "ci_lower": r.ci_lower,
            "ci_upper": r.ci_upper,
            "ci68_lower": r.ci68_lower,
            "ci68_upper": r.ci68_upper,
            "low_confidence": bool(r.low_confidence),
        }
        for r in (have[y] for y in sorted(needed))
    ]
    return rows[0].model_name, points


def _store_forecast(db: Session, country_id: int, model_name: str, points: list[dict]) -> None:
    years = [p["year"] for p in points]
    db.query(Forecast).filter(
        Forecast.country_id == country_id, Forecast.forecast_year.in_(years)
    ).delete(synchronize_session=False)
    for p in points:
        db.add(
            Forecast(
                country_id=country_id,
                model_name=model_name,
                forecast_year=p["year"],
                predicted_gdp=p["predicted_gdp"],
                ci_lower=p.get("ci_lower"),
                ci_upper=p.get("ci_upper"),
                ci68_lower=p.get("ci68_lower"),
                ci68_upper=p.get("ci68_upper"),
                low_confidence=p.get("low_confidence", False),
            )
        )
    db.commit()


def build_forecast(db: Session, iso3: str, horizon: int = 5,
                   model: str = "arima") -> ForecastOut:
    country = db.query(Country).filter(Country.iso3 == iso3).first()
    if not country:
        raise ValueError(f"Unknown country {iso3}")

    wide = data.load_country_series(db, iso3)
    history = _history_points(wide)
    series = data.gdp_series(db, iso3)
    last_year = int(series.index[-1])

    cached = _load_cached_forecast(db, country.id, last_year, horizon)
    if cached and model == "arima":
        model_name, points = cached
    else:
        result = run_forecast(series, horizon, model=model)
        points = to_points(result)
        model_name = result.model_name
        _store_forecast(db, country.id, model_name, points)

    return ForecastOut(iso3=iso3, model_name=model_name, history=history, forecast=points)


def build_compare(db: Session, iso3_list: list[str], horizon: int = 5) -> list[CompareOut]:
    out: list[CompareOut] = []
    for iso3 in iso3_list:
        fc = build_forecast(db, iso3, horizon)
        name = db.query(Country).filter(Country.iso3 == iso3).first().name
        out.append(CompareOut(iso3=iso3, name=name, history=fc.history, forecast=fc.forecast))
    return out


def build_decision(db: Session, iso3: str, horizon: int = 5) -> DecisionOut:
    country = db.query(Country).filter(Country.iso3 == iso3).first()
    if not country:
        raise ValueError(f"Unknown country {iso3}")

    wide = features.add_features(data.load_country_series(db, iso3))
    macro_state = features.latest_macro_state(wide)

    hist_growth = _series_values(wide.get("gdp_yoy"))
    series = data.gdp_series(db, iso3)
    last_hist = float(series.iloc[-1])
    result = run_forecast(series, horizon)
    fcst_growth = _growth_from_levels(result.mean, last_hist)

    payload = decide(iso3, hist_growth, fcst_growth, macro_state)

    # Audit trail.
    db.add(
        Decision(
            country_id=country.id,
            stance=payload["stance"],
            rationale="\n".join(payload["rationale"]),
        )
    )
    db.commit()

    return DecisionOut(**payload)


def _growth_from_levels(levels: list[float], last_hist: float) -> list[float]:
    growth: list[float] = []
    prev = last_hist
    for level in levels:
        growth.append((level / prev - 1.0) * 100.0 if prev else 0.0)
        prev = level
    return growth


def _series_values(series: pd.Series | None) -> list[float]:
    if series is None:
        return []
    return [float(v) for v in series.dropna().tolist()]


def _num(value) -> float | None:  # noqa: ANN001
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# --- PDSS: attribution, optimizer, comparative scenarios --------------------
def _base_levels_and_inflation(db: Session, iso3: str, horizon: int = 5) -> tuple[list[float], float]:
    """Return (baseline forecast levels, latest base inflation) for a country."""
    fc = build_forecast(db, iso3, horizon)
    levels = [p.predicted_gdp for p in fc.forecast]
    wide = features.add_features(data.load_country_series(db, iso3))
    macro_state = features.latest_macro_state(wide)
    base_inflation = macro_state.get(INFLATION)
    return levels, float(base_inflation) if base_inflation is not None else 0.0


def build_explain(db: Session, iso3: str, shocks: dict[str, float], horizon: int = 5) -> ExplainOut:
    levels, _ = _base_levels_and_inflation(db, iso3, horizon)
    drivers = policy.attribute(levels, shocks)
    return ExplainOut(
        iso3=iso3,
        horizon=horizon,
        base_avg_growth=round(policy.base_avg_growth(levels), 6),
        scenario_avg_growth=round(policy.scenario_avg_growth(levels, shocks), 6),
        drivers=[d.as_dict() for d in drivers],
    )


def build_optimize(db: Session, iso3: str, target_growth: float,
                   oil_price_shock: float = 0.0, horizon: int = 5) -> OptimizeOut:
    levels, _ = _base_levels_and_inflation(db, iso3, horizon)
    res = policy.optimize_policy(levels, target_growth, oil_price_shock=oil_price_shock)
    payload = res.as_dict()
    payload["iso3"] = iso3
    return OptimizeOut(**payload)


def build_compare_scenarios(db: Session, iso3: str, shocks: dict[str, float],
                            target_growth: float | None = None, horizon: int = 5) -> CompareScenariosOut:
    levels, base_inflation = _base_levels_and_inflation(db, iso3, horizon)
    result = policy.compare_scenarios(levels, base_inflation, shocks, target_growth)
    result["iso3"] = iso3
    return CompareScenariosOut(**result)


# --- Phase 2: Sectoral forecasts --------------------------------------------
def _latest_sector_shares(db: Session, iso3: str) -> tuple[dict[str, float], int | None]:
    """Return latest {sector: share%} and the year those shares come from."""
    country = db.query(Country).filter(Country.iso3 == iso3).first()
    if not country:
        raise ValueError(f"Unknown country {iso3}")
    wide = data.load_country_series(db, iso3)
    shares: dict[str, float] = {}
    year: int | None = None
    for code in (SECTOR_AGRICULTURE, SECTOR_INDUSTRY, SECTOR_SERVICES):
        if code in wide.columns:
            s = wide[code].dropna()
            if not s.empty:
                shares[code] = float(s.iloc[-1])
                year = int(s.index[-1])
    return shares, year


def build_sectoral_forecast(db: Session, iso3: str, horizon: int = 5) -> SectoralForecastOut:
    """Apply latest sector shares to the aggregate GDP forecast path."""
    fc = build_forecast(db, iso3, horizon)
    shares, shares_year = _latest_sector_shares(db, iso3)
    agr = shares.get(SECTOR_AGRICULTURE, 0.0)
    ind = shares.get(SECTOR_INDUSTRY, 0.0)
    srv = shares.get(SECTOR_SERVICES, 0.0)
    total_share = agr + ind + srv
    if total_share > 0:
        agr, ind, srv = (agr / total_share * 100.0,
                         ind / total_share * 100.0,
                         srv / total_share * 100.0)
    points: list[SectorForecastPoint] = []
    for p in fc.forecast:
        gdp = p.predicted_gdp
        points.append(SectorForecastPoint(
            year=p.year,
            total_gdp=round(gdp, 2),
            agriculture=round(gdp * agr / 100.0, 2),
            industry=round(gdp * ind / 100.0, 2),
            services=round(gdp * srv / 100.0, 2),
            agriculture_share=round(agr, 4),
            industry_share=round(ind, 4),
            services_share=round(srv, 4),
        ))
    return SectoralForecastOut(
        iso3=iso3, model_name=fc.model_name,
        forecast=points, shares_source_year=shares_year,
    )


# --- Phase 2: Narrative explanations ----------------------------------------
def build_narrative_out(db: Session, iso3: str, shocks: dict[str, float],
                        horizon: int = 5) -> NarrativeOut:
    """Combine the deterministic decision + attribution into a prose briefing."""
    country = db.query(Country).filter(Country.iso3 == iso3).first()
    if not country:
        raise ValueError(f"Unknown country {iso3}")

    wide = features.add_features(data.load_country_series(db, iso3))
    macro_state = features.latest_macro_state(wide)
    hist_growth = _series_values(wide.get("gdp_yoy"))
    series = data.gdp_series(db, iso3)
    last_hist = float(series.iloc[-1])
    result = run_forecast(series, horizon)
    fcst_growth = _growth_from_levels(result.mean, last_hist)

    payload = decide(iso3, hist_growth, fcst_growth, macro_state)
    levels = list(result.mean)
    drivers = [d.as_dict() for d in policy.attribute(levels, shocks)]

    facts = NarrativeFacts(
        iso3=iso3,
        country_name=country.name,
        stance=payload["stance"],
        confidence=payload["confidence"],
        horizon=horizon,
        hist_avg_growth=_mean(hist_growth) or 0.0,
        forecast_avg_growth=_mean(fcst_growth) or 0.0,
        latest_inflation=_opt(macro_state.get(INFLATION)),
        latest_debt=_opt(macro_state.get(DEBT)),
        latest_unemployment=_opt(macro_state.get(UNEMPLOYMENT)),
        drivers=drivers,
        rationale=payload["rationale"],
        actions=payload["actions"],
        model_name=result.model_name,
    )
    out = build_narrative(facts)
    return NarrativeOut(
        iso3=iso3, stance=payload["stance"],
        source=out["source"], narrative=out["narrative"],
    )


def _opt(v) -> float | None:  # noqa: ANN001
    return None if v is None else float(v)


def _mean(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None]
    return sum(clean) / len(clean) if clean else None


# --- Phase 2: Multi-user workspaces -----------------------------------------
def create_user_out(db: Session, identity: Identity, req: CreateUserRequest) -> UserOut:
    require_role(identity, "admin")
    user = create_user(db, req.email, req.display_name, req.role)
    return UserOut.model_validate(user)


def create_workspace_out(db: Session, identity: Identity,
                         req: CreateWorkspaceRequest) -> WorkspaceOut:
    require_role(identity, "admin", "analyst")
    if identity.id is None:
        raise ValueError("Cannot create a workspace without a persisted user identity")
    ws = Workspace(
        owner_id=identity.id, name=req.name, description=req.description,
        share_token=generate_api_key(),
    )
    db.add(ws)
    db.commit()
    db.refresh(ws)
    audit(db, identity, "workspace.create", ws.name)
    return WorkspaceOut.model_validate(ws)


def list_workspaces_out(db: Session, identity: Identity) -> list[WorkspaceOut]:
    if identity.id is None:
        return []
    rows = db.query(Workspace).filter(Workspace.owner_id == identity.id).all()
    return [WorkspaceOut.model_validate(w) for w in rows]


def save_scenario_out(db: Session, identity: Identity, workspace_id: int,
                      req: SaveScenarioRequest) -> SavedScenarioOut:
    require_role(identity, "admin", "analyst")
    ws = db.get(Workspace, workspace_id)
    if not ws:
        raise ValueError(f"Unknown workspace {workspace_id}")
    if identity.role != "admin" and ws.owner_id != identity.id:
        raise ValueError("Not permitted to modify another user's workspace")
    country = db.query(Country).filter(Country.iso3 == req.country_iso3).first()
    if not country:
        raise ValueError(f"Unknown country {req.country_iso3}")
    import json as _json
    sc = SavedScenario(
        workspace_id=ws.id, country_id=country.id, name=req.name,
        shocks=_json.dumps(req.shocks), notes=req.notes,
    )
    db.add(sc)
    db.commit()
    db.refresh(sc)
    audit(db, identity, "scenario.save", f"{ws.name}/{req.name}")
    return SavedScenarioOut(
        id=sc.id, workspace_id=sc.workspace_id, country_id=sc.country_id,
        name=sc.name, shocks=req.shocks, notes=sc.notes,
    )


# --- Phase 2: Reporting context ---------------------------------------------
def build_report_context(db: Session, iso3: str, shocks: dict[str, float] | None = None,
                         horizon: int = 5) -> dict:
    """Assemble a full briefing context (numbers + narrative) for the reporter."""
    shocks = shocks or {}
    country = db.query(Country).filter(Country.iso3 == iso3).first()
    if not country:
        raise ValueError(f"Unknown country {iso3}")

    fc = build_forecast(db, iso3, horizon)
    wide = features.add_features(data.load_country_series(db, iso3))
    macro_state = features.latest_macro_state(wide)
    hist_growth = _series_values(wide.get("gdp_yoy"))
    series = data.gdp_series(db, iso3)
    last_hist = float(series.iloc[-1])
    result = run_forecast(series, horizon)
    fcst_growth = _growth_from_levels(result.mean, last_hist)
    payload = decide(iso3, hist_growth, fcst_growth, macro_state)
    drivers = [d.as_dict() for d in policy.attribute(list(result.mean), shocks)]

    facts = NarrativeFacts(
        iso3=iso3, country_name=country.name,
        stance=payload["stance"], confidence=payload["confidence"],
        horizon=horizon,
        hist_avg_growth=_mean(hist_growth) or 0.0,
        forecast_avg_growth=_mean(fcst_growth) or 0.0,
        latest_inflation=_opt(macro_state.get(INFLATION)),
        latest_debt=_opt(macro_state.get(DEBT)),
        latest_unemployment=_opt(macro_state.get(UNEMPLOYMENT)),
        drivers=drivers, rationale=payload["rationale"],
        actions=payload["actions"], model_name=result.model_name,
    )
    narrative = build_narrative(facts)["narrative"]
    return {
        "iso3": iso3,
        "country_name": country.name,
        "horizon": horizon,
        "stance": payload["stance"],
        "confidence": payload["confidence"],
        "model_name": result.model_name,
        "hist_avg_growth": facts.hist_avg_growth,
        "forecast_avg_growth": facts.forecast_avg_growth,
        "latest_inflation": facts.latest_inflation,
        "latest_debt": facts.latest_debt,
        "latest_unemployment": facts.latest_unemployment,
        "forecast": [p.model_dump() for p in fc.forecast],
        "drivers": drivers,
        "actions": payload["actions"],
        "narrative": narrative,
    }