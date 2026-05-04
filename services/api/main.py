from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
from fastapi import FastAPI, HTTPException

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import repo_bootstrap  # noqa: E402

repo_bootstrap.ensure_src_on_path()

from nba_analytics_ml.config import Settings
from nba_analytics_ml.data.io import read_parquet
from nba_analytics_ml.schemas.prediction import PredictRequest, PredictResponse
from nba_analytics_ml.services.mlflow_registry import configure_mlflow, load_model
from nba_analytics_ml.services.predict import predict_proba


app = FastAPI(title="NBA Analytics ML API")


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "nba-analytics-ml-api",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict[str, object]:
    settings = Settings()
    s2d_path = Path(settings.team_s2d_parquet)
    model_uri = settings.model_uri

    model_uri_is_path = bool(model_uri) and (":/" not in str(model_uri))
    model_path_exists = bool(model_uri) and (Path(model_uri).exists() if model_uri_is_path else None)

    return {
        "service": "nba-analytics-ml-api",
        "status": "ok",
        "mlflow_tracking_uri": settings.mlflow_tracking_uri,
        "team_s2d_parquet": str(s2d_path),
        "team_s2d_exists": s2d_path.exists(),
        "model_uri": model_uri,
        "model_uri_is_path": model_uri_is_path,
        "model_path_exists": model_path_exists,
    }


@app.on_event("startup")
def _startup() -> None:
    settings = Settings()
    configure_mlflow(settings.mlflow_tracking_uri)


def _latest_post_snapshot(s2d_df: pd.DataFrame, *, season: str, team_id: int) -> pd.Series:
    df = s2d_df[(s2d_df["season"] == season) & (s2d_df["teamId"] == team_id)]
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No season-to-date data for season={season}, teamId={team_id}")
    df = df.sort_values("gameId")
    return df.iloc[-1]


def _build_inference_row(*, s2d_df: pd.DataFrame, season: str, team_id: int, opp_team_id: int) -> pd.DataFrame:
    team_row = _latest_post_snapshot(s2d_df, season=season, team_id=team_id)
    opp_row = _latest_post_snapshot(s2d_df, season=season, team_id=opp_team_id)

    team_post_cols = [c for c in s2d_df.columns if c.startswith("s2d_post_")]
    if not team_post_cols:
        raise HTTPException(status_code=500, detail="TEAM_S2D_PARQUET missing s2d_post_* columns")

    features: dict[str, float] = {}
    for c in team_post_cols:
        base = c.replace("s2d_post_", "s2d_", 1)
        features[f"team_{base}"] = float(team_row[c])
        features[f"opp_{base}"] = float(opp_row[c])

    return pd.DataFrame([features])


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    settings = Settings()

    s2d_path = Path(settings.team_s2d_parquet)
    if not s2d_path.exists():
        raise HTTPException(status_code=500, detail=f"Team S2D dataset not found: {s2d_path}")

    model_uri = settings.model_uri
    if not model_uri:
        raise HTTPException(
            status_code=500,
            detail="MODEL_URI is not set. Train a model and set MODEL_URI to runs:/<run_id>/model (or similar).",
        )

    s2d_df = read_parquet(s2d_path)
    model = load_model(model_uri)

    features_row = _build_inference_row(
        s2d_df=s2d_df,
        season=req.season,
        team_id=req.team_id,
        opp_team_id=req.opp_team_id,
    )

    p = predict_proba(model, features_row)

    return PredictResponse(
        season=req.season,
        team_id=req.team_id,
        opp_team_id=req.opp_team_id,
        win_probability=float(p),
    )
