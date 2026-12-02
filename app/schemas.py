"""Pydantic schemas and the consistent response envelope."""

from __future__ import annotations

from typing import Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class Meta(BaseModel):
    model_version: str = "0.1.0"
    data_freshness: str | None = None
    warnings: list[str] = Field(default_factory=list)


class Envelope(BaseModel, Generic[T]):
    data: T | None = None
    meta: Meta = Field(default_factory=Meta)
    error: str | None = None


class CountryOut(BaseModel):
    iso3: str
    name: str
    region: str | None = None
    income_level: str | None = None

    model_config = {"from_attributes": True}


class HistoryPoint(BaseModel):
    year: int
    gdp: float | None = None
    gdp_per_capita: float | None = None
    inflation: float | None = None
    unemployment: float | None = None
    debt_to_gdp: float | None = None


class ForecastPoint(BaseModel):
    year: int
    predicted_gdp: float
    ci_lower: float | None = None
    ci_upper: float | None = None
    ci68_lower: float | None = None
    ci68_upper: float | None = None
    low_confidence: bool = False


class ForecastOut(BaseModel):
    iso3: str
    model_name: str
    history: list[HistoryPoint] = Field(default_factory=list)
    forecast: list[ForecastPoint] = Field(default_factory=list)


class CompareOut(BaseModel):
    iso3: str
    name: str
    history: list[HistoryPoint] = Field(default_factory=list)
    forecast: list[ForecastPoint] = Field(default_factory=list)


class ScenarioRequest(BaseModel):
    iso3: str
    shocks: dict[str, float] = Field(default_factory=dict)


class ScenarioOut(BaseModel):
    iso3: str
    base_forecast: list[ForecastPoint] = Field(default_factory=list)
    scenario_forecast: list[ForecastPoint] = Field(default_factory=list)


class DecisionAction(BaseModel):
    action: str
    detail: str


class DecisionOut(BaseModel):
    iso3: str
    stance: str
    confidence: str
    rationale: list[str] = Field(default_factory=list)
    actions: list[DecisionAction] = Field(default_factory=list)


# --- Policy Decision Support System (PDSS) -----------------------------------
class ExplainRequest(BaseModel):
    iso3: str
    shocks: dict[str, float] = Field(default_factory=dict)


class AttributionItem(BaseModel):
    variable: str
    pp: float


class ExplainOut(BaseModel):
    iso3: str
    horizon: int = 5
    base_avg_growth: float
    scenario_avg_growth: float
    drivers: list[AttributionItem] = Field(default_factory=list)


class OptimizeRequest(BaseModel):
    iso3: str
    target_growth: float = Field(..., description="Target 5-yr average GDP growth (%)")
    oil_price_shock: float = 0.0


class OptimizeOut(BaseModel):
    iso3: str = ""
    target_growth: float
    rate_delta: float
    spend_delta: float
    achieved_growth: float
    feasible: bool
    oil_price_shock: float
    message: str


class ScenarioMetricsOut(BaseModel):
    label: str
    avg_growth: float
    cumulative_gdp: float
    inflation: float
    risk_score: float
    path: list[float] = Field(default_factory=list)


class CompareScenariosRequest(BaseModel):
    iso3: str
    shocks: dict[str, float] = Field(default_factory=dict)
    target_growth: float | None = None


class CompareScenariosOut(BaseModel):
    iso3: str
    baseline: ScenarioMetricsOut
    active: ScenarioMetricsOut
    optimized: ScenarioMetricsOut
    optimize: OptimizeOut | None = None


# --- Phase 2: Global coverage + sectoral ------------------------------------
class SectorForecastPoint(BaseModel):
    year: int
    total_gdp: float
    agriculture: float
    industry: float
    services: float
    agriculture_share: float
    industry_share: float
    services_share: float


class SectoralForecastOut(BaseModel):
    iso3: str
    model_name: str
    forecast: list[SectorForecastPoint] = Field(default_factory=list)
    shares_source_year: int | None = None


class OnboardOut(BaseModel):
    discovered: int = 0
    created: int = 0
    indicators_created: int = 0
    message: str = ""


# --- Phase 2: Narrative explanations ----------------------------------------
class NarrativeRequest(BaseModel):
    iso3: str
    shocks: dict[str, float] = Field(default_factory=dict)
    horizon: int = Field(5, ge=1, le=10)


class NarrativeOut(BaseModel):
    iso3: str
    stance: str
    source: str  # 'llm' | 'template'
    narrative: str


# --- Phase 2: Model monitoring ----------------------------------------------
class ModelHealthCard(BaseModel):
    country_id: int
    model_name: str
    horizon: int
    n: int
    mape: float
    rmse: float
    directional_accuracy: float
    health: str  # green | yellow | red


class ModelHealthOut(BaseModel):
    iso3: str
    models: list[ModelHealthCard] = Field(default_factory=list)


class BacktestOut(BaseModel):
    iso3: str
    written: int
    horizon: int


# --- Phase 2: Multi-user workspaces -----------------------------------------
class CreateUserRequest(BaseModel):
    email: str
    display_name: str
    role: str = "viewer"


class UserOut(BaseModel):
    id: int
    email: str
    display_name: str
    role: str
    api_key: str

    model_config = {"from_attributes": True}


class CreateWorkspaceRequest(BaseModel):
    name: str
    description: str | None = None


class WorkspaceOut(BaseModel):
    id: int
    owner_id: int
    name: str
    description: str | None = None
    share_token: str | None = None

    model_config = {"from_attributes": True}


class SaveScenarioRequest(BaseModel):
    country_iso3: str
    name: str
    shocks: dict[str, float] = Field(default_factory=dict)
    notes: str | None = None


class SavedScenarioOut(BaseModel):
    id: int
    workspace_id: int
    country_id: int
    name: str
    shocks: dict[str, float]
    notes: str | None = None

    model_config = {"from_attributes": True}


# --- Phase 2: Nowcasting ----------------------------------------------------
class NowcastOut(BaseModel):
    iso3: str
    period: str
    nowcast_growth: float
    annual_anchor_growth: float
    bridge_adjustment: float
    bridge_inputs: dict[str, float] = Field(default_factory=dict)
    model: str = "bridge-v1"