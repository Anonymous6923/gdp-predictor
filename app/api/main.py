"""FastAPI application: REST endpoints + static React frontend.

Phase 1 endpoints (health, countries, history, forecast, compare, scenario,
decision, ingest) plus the Phase 2 feature set:
  * Global onboarding + sectoral forecasts
  * LLM / template narrative explanations
  * Model monitoring & backtesting
  * Multi-user workspaces & saved scenarios
  * Nowcasting
  * Ensemble forecasting (model selector)
  * Export / reporting (HTML / PDF / Excel)
  * API gateway hardening (rate limit + request logging)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from app import __version__
from app.api import services
from app.auth import Identity, get_identity
from app.config import get_settings
from app.database import get_db
from app.forecasting import available_models
from app.gateway import RateLimiterMiddleware, RequestLogMiddleware
from app.ingestion import (
    ingest_all,
    ingest_sectors,
    onboard_countries,
    onboard_indicators,
)
from app.models import Country, Scenario, ScenarioResult
from app.monitoring import backtest_country, model_health, run_backtest_all
from app.nowcast import compute_nowcast
from app.reporting import build_report
from app.scenario import apply_shocks
from app.schemas import (
    BacktestOut,
    CompareOut,
    CompareScenariosOut,
    CompareScenariosRequest,
    CountryOut,
    CreateUserRequest,
    CreateWorkspaceRequest,
    DecisionOut,
    Envelope,
    ExplainOut,
    ExplainRequest,
    ForecastOut,
    Meta,
    ModelHealthOut,
    NarrativeOut,
    NarrativeRequest,
    NowcastOut,
    OnboardOut,
    OptimizeOut,
    OptimizeRequest,
    SaveScenarioRequest,
    SavedScenarioOut,
    ScenarioOut,
    ScenarioRequest,
    SectoralForecastOut,
    UserOut,
    WorkspaceOut,
)

logging.basicConfig(level=get_settings().log_level.upper())
logger = logging.getLogger(__name__)

app = FastAPI(title="GDP Predictor API", version=__version__)

# Phase 2: gateway hardening middleware.
settings = get_settings()
app.add_middleware(RequestLogMiddleware)
app.add_middleware(
    RateLimiterMiddleware,
    requests=settings.rate_limit_requests,
    window_seconds=settings.rate_limit_window_seconds,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def ok(data, meta: Meta | None = None):  # noqa: ANN001
    return Envelope(data=data, meta=meta or Meta(model_version=__version__))


# --- Phase 1 endpoints ------------------------------------------------------
@app.get("/api/v1/health")
def health() -> Envelope:
    return ok({"status": "ok", "version": __version__})


@app.get("/api/v1/countries")
def countries(db: Session = Depends(get_db)) -> Envelope:
    return ok(services.list_countries(db))


@app.get("/api/v1/countries/{iso3}/history")
def history(iso3: str, db: Session = Depends(get_db)) -> Envelope:
    try:
        return ok(services.load_history(db, iso3))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/v1/countries/{iso3}/forecast")
def forecast(
    iso3: str,
    horizon: int = Query(5, ge=1, le=10),
    model: str = Query("arima", description="arima | naive | ensemble"),
    db: Session = Depends(get_db),
) -> Envelope:
    if model not in available_models():
        raise HTTPException(status_code=400,
                            detail=f"model must be one of {available_models()}")
    try:
        fc = services.build_forecast(db, iso3, horizon, model=model)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    meta = Meta(model_version=__version__, warnings=[])
    return ok(fc, meta)


@app.get("/api/v1/models")
def models() -> Envelope:
    """List available forecasting models (Phase 2 ensemble selector)."""
    return ok({"models": available_models()})


@app.get("/api/v1/compare")
def compare(
    iso3: str = Query(..., description="Comma-separated ISO3 codes"),
    horizon: int = Query(5, ge=1, le=10),
    db: Session = Depends(get_db),
) -> Envelope:
    codes = [c.strip().upper() for c in iso3.split(",") if c.strip()]
    if len(codes) < 2:
        raise HTTPException(status_code=400, detail="Provide at least two ISO3 codes")
    try:
        data = services.build_compare(db, codes, horizon)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return ok(data)


@app.get("/api/v1/decision/{iso3}")
def decision(iso3: str, db: Session = Depends(get_db)) -> Envelope:
    try:
        return ok(services.build_decision(db, iso3))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/v1/scenario")
def scenario(req: ScenarioRequest, db: Session = Depends(get_db)) -> Envelope:
    try:
        fc = services.build_forecast(db, req.iso3)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    country = db.query(Country).filter(Country.iso3 == req.iso3).first()
    base_levels = [p.predicted_gdp for p in fc.forecast]
    scenario_levels = apply_shocks(base_levels, req.shocks)
    scenario_points = [
        {
            "year": fc.forecast[i].year,
            "predicted_gdp": scenario_levels[i],
            "ci_lower": None,
            "ci_upper": None,
            "ci68_lower": None,
            "ci68_upper": None,
            "low_confidence": fc.forecast[i].low_confidence,
        }
        for i in range(len(scenario_levels))
    ]

    scenario_row = Scenario(name=f"{req.iso3} what-if", parameters=json.dumps(req.shocks))
    db.add(scenario_row)
    db.flush()
    for p in scenario_points:
        db.add(ScenarioResult(
            scenario_id=scenario_row.id, country_id=country.id,
            forecast_year=p["year"], predicted_gdp=p["predicted_gdp"],
        ))
    db.commit()

    out = ScenarioOut(iso3=req.iso3, base_forecast=fc.forecast,
                      scenario_forecast=scenario_points)
    return ok(out)


# --- PDSS endpoints ---------------------------------------------------------
@app.post("/api/v1/explain")
def explain(req: ExplainRequest, db: Session = Depends(get_db)) -> Envelope:
    try:
        return ok(services.build_explain(db, req.iso3, req.shocks))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/v1/optimize")
def optimize(req: OptimizeRequest, db: Session = Depends(get_db)) -> Envelope:
    try:
        return ok(services.build_optimize(
            db, req.iso3, req.target_growth, oil_price_shock=req.oil_price_shock))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/v1/compare-scenarios")
def compare_scenarios(req: CompareScenariosRequest, db: Session = Depends(get_db)) -> Envelope:
    try:
        return ok(services.build_compare_scenarios(
            db, req.iso3, req.shocks, target_growth=req.target_growth))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# --- Phase 2: global coverage + sectoral ------------------------------------
@app.post("/api/v1/onboard", dependencies=[])
def onboard(
    limit: int | None = Query(None, ge=1, le=400),
    db: Session = Depends(get_db),
) -> Envelope:
    """Auto-discover World Bank economies + ensure sectoral indicators exist."""
    try:
        c = onboard_countries(db, limit=limit)
        i = onboard_indicators(db)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return ok(OnboardOut(
        discovered=c["discovered"], created=c["created"],
        indicators_created=i["created"],
        message="Onboarding complete.",
    ))


@app.get("/api/v1/countries/{iso3}/sectors")
def sectors(iso3: str, horizon: int = Query(5, ge=1, le=10),
            db: Session = Depends(get_db)) -> Envelope:
    try:
        return ok(services.build_sectoral_forecast(db, iso3, horizon))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/v1/countries/{iso3}/ingest-sectors")
def ingest_country_sectors(iso3: str, db: Session = Depends(get_db)) -> Envelope:
    try:
        written = ingest_sectors(db, iso3)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return ok({"iso3": iso3, "written": written})


# --- Phase 2: narrative -----------------------------------------------------
@app.post("/api/v1/narrative")
def narrative(req: NarrativeRequest, db: Session = Depends(get_db)) -> Envelope:
    try:
        return ok(services.build_narrative_out(db, req.iso3, req.shocks, req.horizon))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# --- Phase 2: monitoring & backtesting --------------------------------------
@app.post("/api/v1/backtest/{iso3}")
def backtest(iso3: str, horizon: int = Query(5, ge=1, le=10),
             db: Session = Depends(get_db)) -> Envelope:
    try:
        return ok(BacktestOut(**backtest_country(db, iso3, horizon)))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/v1/backtest")
def backtest_all(horizon: int = Query(5, ge=1, le=10),
                 db: Session = Depends(get_db)) -> Envelope:
    return ok(run_backtest_all(db, horizon))


@app.get("/api/v1/monitor/{iso3}")
def monitor(iso3: str, db: Session = Depends(get_db)) -> Envelope:
    try:
        return ok(ModelHealthOut(**model_health(db, iso3)))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# --- Phase 2: nowcasting ----------------------------------------------------
@app.get("/api/v1/countries/{iso3}/nowcast")
def nowcast(iso3: str, db: Session = Depends(get_db)) -> Envelope:
    try:
        return ok(NowcastOut(**compute_nowcast(db, iso3).as_dict()))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# --- Phase 2: multi-user workspaces -----------------------------------------
@app.post("/api/v1/users", response_model=None)
def create_user_ep(req: CreateUserRequest, db: Session = Depends(get_db),
                   identity: Identity = Depends(get_identity)) -> Envelope:
    try:
        return ok(services.create_user_out(db, identity, req))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v1/workspaces")
def create_workspace_ep(req: CreateWorkspaceRequest, db: Session = Depends(get_db),
                        identity: Identity = Depends(get_identity)) -> Envelope:
    try:
        return ok(services.create_workspace_out(db, identity, req))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/workspaces")
def list_workspaces_ep(db: Session = Depends(get_db),
                       identity: Identity = Depends(get_identity)) -> Envelope:
    return ok(services.list_workspaces_out(db, identity))


@app.post("/api/v1/workspaces/{workspace_id}/scenarios")
def save_scenario_ep(workspace_id: int, req: SaveScenarioRequest,
                     db: Session = Depends(get_db),
                     identity: Identity = Depends(get_identity)) -> Envelope:
    try:
        return ok(services.save_scenario_out(db, identity, workspace_id, req))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --- Phase 2: reporting / export --------------------------------------------
@app.get("/api/v1/report/{iso3}")
def report(iso3: str, fmt: str = Query("html", description="html | pdf | xlsx"),
           horizon: int = Query(5, ge=1, le=10),
           db: Session = Depends(get_db)) -> Response:
    if fmt not in ("html", "pdf", "xlsx"):
        raise HTTPException(status_code=400, detail="fmt must be html|pdf|xlsx")
    try:
        ctx = services.build_report_context(db, iso3, horizon=horizon)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    payload, media_type, suffix = build_report(ctx, fmt)
    filename = f"gdp_briefing_{iso3}.{suffix}"
    return Response(content=payload, media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


# --- Admin ------------------------------------------------------------------
def _require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    expected = get_settings().admin_token
    if expected and x_admin_token != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing admin token")


@app.post("/api/v1/ingest", dependencies=[Depends(_require_admin)])
def ingest(db: Session = Depends(get_db)) -> Envelope:
    results = ingest_all(db)
    return ok({"ingested": results})


# --- Static React frontend (no-build ESM) -------------------------------------
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not built")
    return FileResponse(str(index_file))