from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import repo_bootstrap  # noqa: E402

repo_bootstrap.ensure_src_on_path()

import mlflow
import pandas as pd

from nba_analytics_ml.config import Settings
from nba_analytics_ml.data.io import read_parquet
from nba_analytics_ml.features.dataset import build_matchup_dataset
from nba_analytics_ml.models.train import mlflow_log_run, train_win_model


def main() -> None:
    settings = Settings()

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    df = read_parquet(settings.team_reg_parquet)
    built = build_matchup_dataset(df)

    train_result = train_win_model(built.dataset, feature_cols=built.feature_cols)

    run_id = mlflow_log_run(
        experiment_name=settings.mlflow_experiment_name,
        model=train_result.model,
        metrics=train_result.metrics,
        params={
            "model": "logreg_calibrated_isotonic",
            "dataset": Path(settings.team_reg_parquet).name,
        },
        artifact_feature_cols=built.feature_cols,
        registered_model_name=None,
    )

    print(f"MLflow run_id: {run_id}")
    print("Metrics:")
    for k, v in train_result.metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
