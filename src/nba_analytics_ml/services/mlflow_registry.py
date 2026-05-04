from __future__ import annotations

import mlflow
import mlflow.sklearn


def configure_mlflow(tracking_uri: str) -> None:
    mlflow.set_tracking_uri(tracking_uri)


def load_model(model_uri: str):
    # Works with:
    # - runs:/<run_id>/model
    # - models:/<name>/<stage>
    # - local paths
    #
    # We intentionally load the underlying sklearn object so we can use predict_proba.
    return mlflow.sklearn.load_model(model_uri)
