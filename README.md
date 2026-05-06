
# NBA Analytics + ML (End-to-End)

End-to-end NBA analytics project with a production-shaped workflow:

- **Data**: season game logs (team + player; regular + postseason) stored as Parquet.
- **ML**: train a classifier that predicts **win probability** for a matchup using **season-to-date stats prior to the game** for both teams (no leakage from the current game, and only games from the same season).
- **App**: an analytics-first UI (in the spirit of nba.com) with a **Games Today** view that shows predicted win % for today’s matchups.
- **MLOps-ish practices**: experiment tracking + model registry (MLflow), API serving (FastAPI), type-safe schemas (Pydantic), optional containerization (Docker) and optional DB (Postgres).

This repo currently uses `uv` for dependency management.

## What You Already Have

You said you already have season datasets for **2021–2022 through 2025–2026**, formatted as:

- `data/processed/app/team/team_all_reg.parquet`
- `data/processed/app/team/team_all_post.parquet`
- `data/processed/app/player/player_all_reg.parquet`
- `data/processed/app/player/player_all_post.parquet`

These files are treated as the primary “clean” inputs for modeling and the app.

## Core Modeling Requirement (No Leakage)

For each team-game row, the feature set must be computed from:

- The team’s games **earlier in the same season only** (strictly before the current game)
- The opponent’s games **earlier in the same season only** (strictly before the current game)

The target is `win ∈ {0,1}` for that row, and the model outputs a calibrated probability $P(\text{win}=1)$.

## Proposed Architecture

- **Feature engineering / training** (offline):
	- Build season-to-date features (rolling/expanding aggregates shifted by 1 game).
	- Train + evaluate model(s).
	- Track everything in MLflow: params, metrics, artifacts, model.

- **Model serving** (online):
	- FastAPI loads the production model from MLflow (or from a local artifact path for dev).
	- Exposes endpoints like `POST /predict` and `GET /games/today`.

- **Analytics app**:
	- Streamlit frontend consumes FastAPI.
	- Provides:
		- Team / season analytics pages (tables/plots)
		- “Games Today” page with predicted win % for each matchup

## Tech Stack (Target)

- Data: Parquet (`pandas`, `fastparquet`)
- ML: scikit-learn + probability calibration
- Experiment tracking / registry: MLflow
- API: FastAPI + Pydantic
- UI: Streamlit
- Containers (optional): Docker (+ docker-compose)
- DB (optional): Postgres (commonly used as MLflow backend store; can also store app metadata)

## Repo Layout (Current + Intended)

Current top-level folders:

- `data/` — raw/processed/app/modeling datasets
- `notebooks/` — exploration, ingestion, and modeling notebooks
- `scripts/` — runnable jobs (ingest/build-features/train/serve)
- `src/` — reusable python package code (feature pipelines, schemas, services)
- `app/` — Streamlit app code (frontend)

Planned “production-shaped” structure (what we’ll scaffold next):

- `src/nba_analytics_ml/`
	- `data/` (I/O helpers, dataset contracts)
	- `features/` (season-to-date feature builder)
	- `models/` (training, evaluation, calibration)
	- `schemas/` (Pydantic request/response models)
	- `services/` (MLflow model loader, prediction service)
- `services/api/` — FastAPI app
- `app/` — Streamlit UI
- `scripts/` — entrypoints for jobs
- `docker/` + `docker-compose.yml` (optional)

## Getting Started (Dev)

### 1) Install dependencies

From the repo root:

```bash
uv sync
```

If VS Code still can’t resolve imports, ensure it’s using the repo interpreter at `.venv/bin/python`.

### 2) Verify your environment

```bash
uv run python -c "import pandas as pd; import mlflow; import sklearn; print('ok')"
```

### 3) MLflow UI (local)

For simple local development, you can use a local `mlruns/` folder:

```bash
uv run mlflow ui --host 127.0.0.1 --port 5000
```

## Run The Pipeline (End-to-End)

All commands assume you are in the repo root.

### A) Cache today’s schedule (daily)

Creates a Parquet file at `data/processed/app/schedule/games_YYYY-MM-DD.parquet`.

```bash
uv run python scripts/cache_schedule.py
```

You can also cache a specific date (useful for testing):

```bash
uv run python scripts/cache_schedule.py --date 2026-05-01
```

### B) Build features (no leakage)

This produces two artifacts:

- `TEAM_S2D_PARQUET` (per-team season-to-date table, including `s2d_post_*` snapshots)
- `FEATURE_DATASET_PARQUET` (matchup dataset with pre-game features for training)

```bash
uv run python scripts/build_features.py
```

### C) Train model (MLflow tracked)

```bash
uv run python scripts/train_model.py
```

After training, set `MODEL_URI` in your `.env` (example):

- `MODEL_URI=runs:/<run_id>/model`

### D) Start the API

```bash
uv run uvicorn services.api.main:app --reload --port 8000
```

### E) Start the Streamlit app

```bash
uv run streamlit run app/streamlit_app.py --server.port 8501
```

## Open The App From Your Phone (Same Wi1Fi)

If your phone is on the same network as your laptop, you can expose both Streamlit and the FastAPI service to your LAN.

### 1) Start the API on all interfaces

```bash
uv run uvicorn services.api.main:app --reload --host 0.0.0.0 --port 8000
```

### 2) Start Streamlit on all interfaces

```bash
uv run streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

### 3) Find your laptops LAN IP and open it on your phone

- On macOS: `System Settings -> Network` (look for an IP like `10.x.x.x` or `192.168.x.x`).
- Then on your phone, visit: `http://<LAN_IP>:8501`

In the sidebar, set **API URL** to: `http://<LAN_IP>:8000`.

## Public URL (Free): GitHub + Render

This option gives you a real public URL you can open from anywhere.

### 1) Put the project on GitHub

- Create a new GitHub repo
- Push this project to it

### 2) Deploy both services on Render using the blueprint

This repo includes a Render blueprint at `render.yaml` that deploys:

- `nba-analytics-api` (FastAPI on port 8000)
- `nba-analytics-streamlit` (Streamlit UI)

Steps:

1. Go to Render New Blueprint
2. Connect your GitHub repo
3. Render will detect `render.yaml` and create both services

### 3) Configure the Streamlit service to call the API

In Render Environment for the Streamlit service, set:

- `API_URL=https://<your-api-service>.onrender.com`

The app accepts either the base URL (recommended) or the full predict endpoint:

- Base: `https://<your-api-service>.onrender.com`
- Also OK: `https://<your-api-service>.onrender.com/predict`

After that, your public app URL will be:

- `https://<your-streamlit-service>.onrender.com`

### Important notes about data/model

- The UI reads Parquet files from `data/processed/...`.
	- If those files are not present in the deployed container, the UI will still load but will show warnings and empty tables.
- The prediction API requires both:
	- `TEAM_S2D_PARQUET` (the season-to-date dataset)
	- `MODEL_URI` (an MLflow model URI/path)

For a first public demo, its common to deploy the UI first (analytics only), then wire up the API once youve decided how you want to host the data/model artifacts.

## Smoke Test (Optional)

After training prints a `run_id`, you can quickly verify the API prediction logic without running a server:

```bash
MODEL_URI=runs:/<run_id>/model uv run python - <<'PY'
from fastapi.testclient import TestClient

from services.api.main import app

client = TestClient(app)
resp = client.post(
    "/predict",
    json={"season": "2024-25", "team_id": 1610612747, "opp_team_id": 1610612738},
)
print(resp.status_code)
print(resp.json())
PY
```

## Notes

- This repo pins `pandas<3` because current MLflow releases require it.
- The “Games Today” view uses each team’s latest `s2d_post_*` snapshot as the pre-game input for today.

