# GDP Predictor

A GDP prediction dashboard that forecasts **5 years ahead** for user-selected
countries, compares them side-by-side, runs **what-if scenarios**, and emits
**rule-based** policy/investment suggestions — with honest uncertainty
(fan charts with 68% / 95% confidence bands).

Built per the architectural blueprint in
`1796183150273-gdp-predictor-architecture.md`.

## Stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ (developed on 3.13) |
| Backend API | FastAPI (OpenAPI docs at `/docs`) |
| Frontend | React 18 (no-build ESM via CDN) served statically by FastAPI |
| DB (dev) | SQLite (`gdp_predictor.db`) |
| DB (prod) | PostgreSQL (set `DATABASE_URL`) |
| Forecasts | ARIMA (statsmodels) baseline + naive fallback, cached in `forecasts` table |
| Data source | World Bank Open Data API (disk-cached, exponential backoff) |
| Migrations | Alembic |

> **Frontend note:** The plan recommended Streamlit; per user decision this
> uses **React + FastAPI**. Because Node.js is not installed in this
> environment, the React app is a single-file, no-build ESM page
> (`app/static/index.html`) using React UMD + htm + Plotly.js, with all vendor
> assets served locally from `app/static/vendor/` (no CDN / no SRI risk). It
> runs with a Python-only toolchain and can be migrated to a Vite/React build
> later without changing the API contract.

> **Admin endpoints:** `POST /api/v1/ingest` is gated by an optional shared
> token. Set `ADMIN_TOKEN` in `.env` to require `X-Admin-Token`; leave empty to
> allow open access in local development only.

## Quick start

```powershell
# 1. Create venv and install
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. (optional) create .env
Copy-Item .env.example .env

# 3. Run migrations (or let run.py auto-create tables for dev)
alembic upgrade head

# 4. Ingest World Bank data for the 5 pilot countries, then serve
python run.py --ingest

# Open http://127.0.0.1:8000
```

`python run.py` (without `--ingest`) serves immediately; use
`POST /api/v1/ingest` to populate data on demand.

## Pilot countries

USA, DEU, MYS, CHN, IND.

## API

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/health` | GET | Liveness + version |
| `/api/v1/countries` | GET | Country list |
| `/api/v1/countries/{iso3}/history` | GET | Historical indicators |
| `/api/v1/countries/{iso3}/forecast` | GET | 5-yr forecast + CIs (`?horizon=5`) |
| `/api/v1/compare` | GET | Compare countries (`?iso3=USA,DEU`) |
| `/api/v1/scenario` | POST | What-if `{iso3, shocks}` |
| `/api/v1/decision/{iso3}` | GET | Rule-based stance + actions |
| `/api/v1/ingest` | POST | Trigger ingestion |

All responses use the envelope `{data, meta, error}`.

## Tests

```powershell
pytest
```

## Phase-2 features (active)

Phase 2 adds production-grade intelligence & scale. **No LLM ever touches the
numeric forecast or core policy logic** — the decision engine stays
deterministic and rule-based; the LLM layer only narrates already-computed
numbers (and falls back to a deterministic template when disabled).

| # | Feature | Endpoint(s) |
|---|---|---|
| 1 | **Global coverage + sectoral forecasts** — auto-onboard 180+ World Bank economies; services/industry/agriculture GDP splits | `POST /api/v1/onboard`, `GET /api/v1/countries/{iso3}/sectors`, `POST /api/v1/countries/{iso3}/ingest-sectors` |
| 2 | **Narrative explanations (RAG, LLM-optional)** — plain-English briefings; deterministic template when `LLM_ENABLED=false` | `POST /api/v1/narrative` |
| 3 | **Model monitoring & backtesting** — MAPE/RMSE/directional accuracy + traffic-light drift alerts | `POST /api/v1/backtest/{iso3}`, `POST /api/v1/backtest`, `GET /api/v1/monitor/{iso3}` |
| 4 | **Multi-user workspaces** — roles (admin/analyst/viewer), saved scenarios, audit log | `POST /api/v1/users`, `POST/GET /api/v1/workspaces`, `POST /api/v1/workspaces/{id}/scenarios` |
| 5 | **Nowcasting** — high-frequency bridge equation to beat the World Bank lag | `GET /api/v1/countries/{iso3}/nowcast` |
| 6 | **Ensemble forecasting** — ARIMA + naive + drift, CV-weighted; `?model=ensemble` | `GET /api/v1/models`, `GET /api/v1/countries/{iso3}/forecast?model=ensemble` |
| 7 | **Export / reporting** — branded HTML / PDF / Excel briefings | `GET /api/v1/report/{iso3}?fmt=html\|pdf\|xlsx` |
| 8 | **API gateway hardening** — per-client rate limiting + structured request logging | middleware (automatic) |

Enable the LLM narrative by setting `LLM_ENABLED=true` and `LLM_API_KEY` in
`.env` (OpenAI-compatible or Anthropic). PDF export uses WeasyPrint if
installed, otherwise returns HTML.

## Phase-2 hooks (reserved, not active)

`LLM_ENABLED`, `LLM_PROVIDER`, `LLM_API_KEY` exist in `.env.example` and
`Settings` for a future LLM/RAG explanation layer. **No LLM touches the
numeric forecast or core policy logic** — the decision engine is deterministic
and rule-based by design.

## Project layout

```
app/
  config.py          settings (.env)
  database.py        engine/session/Base
  models.py          SQLAlchemy ORM (incl. Phase 2 tables)
  schemas.py         Pydantic + response envelope
  constants.py       pilot countries + WB indicators + sectors
  data.py            DB -> pandas
  features.py        derived features
  decision.py        rule-based engine
  scenario.py        what-if shocks
  policy.py          attribution / optimizer / comparative metrics
  explain.py         Phase 2: narrative layer (LLM-optional)
  nowcast.py         Phase 2: high-frequency bridge nowcast
  auth.py            Phase 2: API-key auth + roles
  gateway.py         Phase 2: rate limit + request logging middleware
  ingestion/         World Bank client + service (global onboarding, sectors)
  forecasting/       ARIMA + naive + drift + ensemble (CV) + service
  monitoring/        Phase 2: backtesting + model health
  reporting/         Phase 2: HTML/PDF/Excel report engine
  api/               FastAPI app + response builders
  static/index.html  React (no-build) frontend
alembic/             migrations
tests/               pytest + httpx (incl. test_phase2.py)
run.py               server entrypoint
```