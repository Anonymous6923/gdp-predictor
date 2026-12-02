"""Phase 2 integration tests: onboarding, narrative, monitoring, workspaces,
nowcasting, ensemble, reporting, and gateway hardening.

Uses an isolated in-memory SQLite DB with synthetic data (no network).
"""

from __future__ import annotations

import importlib
import math

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.constants import (
    DEBT,
    GDP,
    GDP_GROWTH,
    GDP_PC,
    HF_INDICATORS,
    INFLATION,
    POPULATION,
    SECTOR_AGRICULTURE,
    SECTOR_INDUSTRY,
    SECTOR_SERVICES,
    UNEMPLOYMENT,
)
from app.database import Base, get_db
from app.models import Country, Indicator, MacroData


@pytest.fixture()
def client():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    session = TestingSession()
    usa = Country(iso3="USA", name="United States", region="North America",
                  income_level="High income")
    deu = Country(iso3="DEU", name="Germany", region="Europe & Central Asia",
                  income_level="High income")
    session.add_all([usa, deu])
    session.flush()

    codes = {
        GDP: "GDP", GDP_PC: "GDPPC", GDP_GROWTH: "GDPPG", INFLATION: "INFL",
        UNEMPLOYMENT: "UNEMP", DEBT: "DEBT", POPULATION: "POP",
        SECTOR_AGRICULTURE: "AGR", SECTOR_INDUSTRY: "IND", SECTOR_SERVICES: "SRV",
    }
    for ind in HF_INDICATORS:
        codes[ind["code"]] = ind["code"][:8]
    id_map = {}
    for code, name in codes.items():
        ind = Indicator(code=code, name=name)
        session.add(ind)
        session.flush()
        id_map[code] = ind.id

    for country in (usa, deu):
        for year in range(2000, 2021):
            gdp = 1.0e12 * math.exp(0.03 * (year - 2000))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[GDP],
                                  year=year, value=gdp))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[GDP_PC],
                                  year=year, value=gdp / 3.0e8))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[GDP_GROWTH],
                                  year=year, value=3.0))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[INFLATION],
                                  year=year, value=2.5))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[UNEMPLOYMENT],
                                  year=year, value=5.0))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[DEBT],
                                  year=year, value=60.0))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[POPULATION],
                                  year=year, value=3.0e8))
            # Sectoral shares sum to 100.
            session.add(MacroData(country_id=country.id,
                                  indicator_id=id_map[SECTOR_AGRICULTURE],
                                  year=year, value=5.0))
            session.add(MacroData(country_id=country.id,
                                  indicator_id=id_map[SECTOR_INDUSTRY],
                                  year=year, value=25.0))
            session.add(MacroData(country_id=country.id,
                                  indicator_id=id_map[SECTOR_SERVICES],
                                  year=year, value=70.0))
            for ind in HF_INDICATORS:
                session.add(MacroData(country_id=country.id,
                                      indicator_id=id_map[ind["code"]],
                                      year=year, value=50.0 + (year - 2000)))
    session.commit()
    session.close()

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    main = importlib.import_module("app.api.main")
    # Disable rate limiting for deterministic tests.
    main.app.dependency_overrides[get_db] = override_get_db
    with TestClient(main.app) as c:
        yield c
    main.app.dependency_overrides.clear()


# --- Feature 1: sectoral ----------------------------------------------------
def test_sectors(client):
    r = client.get("/api/v1/countries/USA/sectors?horizon=5")
    assert r.status_code == 200
    d = r.json()["data"]
    assert len(d["forecast"]) == 5
    p = d["forecast"][0]
    # Sectors must sum to total GDP.
    assert abs(p["agriculture"] + p["industry"] + p["services"] - p["total_gdp"]) < 1.0
    assert d["shares_source_year"] is not None


# --- Feature 2: narrative ---------------------------------------------------
def test_narrative_template(client):
    r = client.post("/api/v1/narrative", json={"iso3": "USA", "shocks": {}})
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["source"] in ("template", "llm")
    assert len(d["narrative"]) > 50
    assert "United States" in d["narrative"]


# --- Feature 3: monitoring --------------------------------------------------
def test_backtest_and_monitor(client):
    r = client.post("/api/v1/backtest/USA?horizon=3")
    assert r.status_code == 200
    assert r.json()["data"]["written"] > 0
    r2 = client.get("/api/v1/monitor/USA")
    assert r2.status_code == 200
    models = r2.json()["data"]["models"]
    assert models, "expected at least one model health card"
    card = models[0]
    assert card["health"] in ("green", "yellow", "red")
    assert card["mape"] >= 0.0


# --- Feature 4: workspaces --------------------------------------------------
def test_workspace_flow(client):
    # Create a user (admin open in dev).
    r = client.post("/api/v1/users", json={
        "email": "a@b.com", "display_name": "Alice", "role": "analyst"})
    assert r.status_code == 200
    # Create a workspace.
    r = client.post("/api/v1/workspaces", json={"name": "Q3 Baseline"})
    assert r.status_code == 200
    ws_id = r.json()["data"]["id"]
    # Save a scenario into it.
    r = client.post(f"/api/v1/workspaces/{ws_id}/scenarios", json={
        "country_iso3": "USA", "name": "Oil shock",
        "shocks": {"oil_price_shock": 30.0}})
    assert r.status_code == 200
    assert r.json()["data"]["shocks"]["oil_price_shock"] == 30.0
    # List workspaces.
    r = client.get("/api/v1/workspaces")
    assert r.status_code == 200
    assert any(w["id"] == ws_id for w in r.json()["data"])


# --- Feature 5: nowcasting --------------------------------------------------
def test_nowcast(client):
    r = client.get("/api/v1/countries/USA/nowcast")
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["period"].count("-Q") == 1
    assert d["annual_anchor_growth"] != 0.0
    assert "bridge_inputs" in d


# --- Feature 6: ensemble ----------------------------------------------------
def test_models_listed(client):
    r = client.get("/api/v1/models")
    assert r.status_code == 200
    assert "ensemble" in r.json()["data"]["models"]


def test_ensemble_forecast(client):
    r = client.get("/api/v1/countries/USA/forecast?horizon=5&model=ensemble")
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["model_name"] == "ensemble"
    assert len(d["forecast"]) == 5
    for p in d["forecast"]:
        assert p["ci_lower"] is not None and p["ci_upper"] is not None


def test_bad_model_rejected(client):
    r = client.get("/api/v1/countries/USA/forecast?model=bogus")
    assert r.status_code == 400


# --- Feature 7: reporting ---------------------------------------------------
def test_report_html(client):
    r = client.get("/api/v1/report/USA?fmt=html")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert b"United States" in r.content


def test_report_xlsx(client):
    r = client.get("/api/v1/report/USA?fmt=xlsx")
    assert r.status_code == 200
    assert "spreadsheetml" in r.headers["content-type"]
    assert len(r.content) > 100


def test_report_bad_format(client):
    r = client.get("/api/v1/report/USA?fmt=doc")
    assert r.status_code == 400